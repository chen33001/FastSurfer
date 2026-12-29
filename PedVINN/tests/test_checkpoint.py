"""Checkpoint contracts with tiny models; no participant data or downloaded weights."""

import random
from dataclasses import asdict

import numpy as np
import pytest
import torch

from PedVINN.config.defaults import load_config
from PedVINN.data_loader.data_utils import file_sha256
from PedVINN.utils.checkpoint import TrainingState, initialize_pretrained, load_resume, save_resume


def components():
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2)
    return model, optimizer, scheduler


@pytest.mark.parametrize("plane,classes", [("axial", 79), ("coronal", 79), ("sagittal", 51)])
def test_config_preserves_original_model_and_class_spaces(plane, classes):
    cfg = load_config(plane)
    assert cfg.MODEL.MODEL_NAME == "FastSurferVINN"
    assert cfg.MODEL.NUM_CLASSES == classes
    assert cfg.MODEL.NUM_CHANNELS == 7
    assert cfg.MODEL.HEIGHT == 256
    assert cfg.is_frozen()
    small = load_config(plane, smoke_size=32)
    assert small.MODEL.HEIGHT == small.DATA.PADDED_SIZE == 32
    assert small.MODEL.NUM_FILTERS == cfg.MODEL.NUM_FILTERS


@pytest.mark.parametrize("plane,size", [("unknown", None), ("axial", 17), ("axial", 0)])
def test_invalid_plane_or_smoke_shape_is_rejected(plane, size):
    with pytest.raises(ValueError):
        load_config(plane, size)


def test_pretraining_only_loads_model_and_resets_experiment_state(tmp_path):
    source, _, _ = components()
    path = tmp_path / "adult.pkl"
    torch.save(
        {
            "model_state": source.state_dict(),
            "epoch": 68,
            "best_metric": 2.4,
            "optimizer_state": {"adult": True},
            "scheduler_state": {"adult": True},
        },
        path,
    )
    model, optimizer, scheduler = components()
    state = initialize_pretrained(model, path, file_sha256(path))
    assert asdict(state) == asdict(TrainingState())
    assert state.best_score is None and state.next_epoch == state.global_step == state.bad_epochs == 0
    assert optimizer.state_dict()["state"] == {}
    assert scheduler.last_epoch == 0
    for key, value in source.state_dict().items():
        assert torch.equal(value, model.state_dict()[key])


def test_checksum_failure_precedes_deserialization(tmp_path, monkeypatch):
    path = tmp_path / "corrupt.pkl"
    path.write_bytes(b"corrupt")
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("Unverified file was loaded"))
    with pytest.raises(ValueError, match="checksum"):
        initialize_pretrained(components()[0], path, "0" * 64)


@pytest.mark.parametrize("kind", ["missing", "shape", "unexpected"])
def test_strict_loading_rejects_mismatched_keys_and_shapes(tmp_path, kind):
    model, _, _ = components()
    state = model.state_dict()
    if kind == "missing":
        del state["bias"]
    elif kind == "shape":
        state["weight"] = torch.ones(4, 3)
    else:
        state["extra"] = torch.ones(1)
    path = tmp_path / "mismatch.pkl"
    torch.save({"model_state": state}, path)
    with pytest.raises(RuntimeError):
        initialize_pretrained(model, path, file_sha256(path))


def test_resume_restores_training_rng_and_sampler_state(tmp_path):
    torch.manual_seed(123)
    random.seed(123)
    np.random.seed(123)
    model, optimizer, scheduler = components()
    model(torch.ones(1, 3)).sum().backward()
    optimizer.step()
    scheduler.step()
    state = TrainingState(
        next_epoch=2, global_step=7, best_score=0.8, bad_epochs=1, sampler_state={"epoch": 1, "position": 7}
    )
    identity = {"run": "test", "plane": "axial", "config": "fixed", "manifest_sha256": "abc"}
    path = tmp_path / "resume.pt"
    save_resume(path, model, optimizer, scheduler, state, identity)
    expected = (random.random(), np.random.random(), torch.rand(3))
    restored, new_optimizer, new_scheduler = components()
    actual_state = load_resume(path, restored, new_optimizer, new_scheduler, identity)
    assert actual_state == state
    assert new_scheduler.state_dict() == scheduler.state_dict()
    assert new_optimizer.param_groups[0]["lr"] == optimizer.param_groups[0]["lr"]
    for key in optimizer.state_dict()["state"]:
        for name, value in optimizer.state_dict()["state"][key].items():
            assert torch.equal(value, new_optimizer.state_dict()["state"][key][name])
    assert random.random() == expected[0]
    assert np.random.random() == expected[1]
    assert torch.equal(torch.rand(3), expected[2])
    for key, value in model.state_dict().items():
        assert torch.equal(value, restored.state_dict()[key])
    # The next optimization step must agree with uninterrupted execution too.
    for candidate, opt, schedule in ((model, optimizer, scheduler), (restored, new_optimizer, new_scheduler)):
        opt.zero_grad(set_to_none=True)
        candidate(torch.ones(1, 3)).sum().backward()
        opt.step()
        schedule.step()
    for key, value in model.state_dict().items():
        assert torch.equal(value, restored.state_dict()[key])
    assert optimizer.param_groups[0]["lr"] == new_optimizer.param_groups[0]["lr"]
    with pytest.raises(FileExistsError):
        save_resume(path, model, optimizer, scheduler, state, identity)
    with pytest.raises(ValueError, match="identity"):
        load_resume(path, restored, new_optimizer, new_scheduler, {**identity, "run": "other"})


def test_adult_checkpoint_cannot_be_resumed_as_pedvinn(tmp_path):
    model, optimizer, scheduler = components()
    path = tmp_path / "adult.pt"
    torch.save({"model_state": model.state_dict(), "epoch": 68}, path)
    with pytest.raises(ValueError, match="PedVINN"):
        load_resume(path, model, optimizer, scheduler, {"run": "new"})


def test_resume_rejects_different_optimizer_class(tmp_path):
    model, optimizer, scheduler = components()
    path = tmp_path / "resume.pt"
    identity = {"run": "same"}
    save_resume(path, model, optimizer, scheduler, TrainingState(), identity)
    changed_optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
    with pytest.raises(ValueError, match="class mismatch"):
        load_resume(path, model, changed_optimizer, scheduler, identity)
