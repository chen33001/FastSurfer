"""Training orchestration contracts using published synthetic shards and tiny models."""

import json
from dataclasses import asdict

import pytest
import torch

from PedVINN.config.training import get_training_config
from PedVINN.data_loader.data_utils import file_sha256
from PedVINN.run_model import main
from PedVINN.train import Trainer
from PedVINN.utils.checkpoint import TrainingState, load_resume, save_resume


class TinyVINN(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.dropout = torch.nn.Dropout2d(0.2)
        self.conv = torch.nn.Conv2d(7, cfg.MODEL.NUM_CLASSES, 1)

    def forward(self, image, scales):
        return self.conv(self.dropout(image))


def config(**changes):
    options = {
        "TRAIN.BATCH_SIZE": 2,
        "TRAIN.NUM_STEPS": 2,
        "TRAIN.NUM_EPOCHS": 2,
        "TRAIN.EARLY_STOPPING_PATIENCE": 0,
        "TEST.BATCH_SIZE": 8,
        "RNG_SEED": 19,
        "OPTIMIZER.BASE_LR": 0.001,
        "OPTIMIZER.OPTIMIZING_METHOD": "adamW",
        "OPTIMIZER.LR_SCHEDULER": "NoScheduler",
        "PEDVINN.MAX_STEPS": 4,
        "PEDVINN.MAX_SECONDS": 600.0,
        "PEDVINN.VALIDATE_EVERY": 1,
        "PEDVINN.CHECKPOINT_STEPS": 1,
        "PEDVINN.DEVICE": "cpu",
    }
    options.update(changes)
    overrides = [item for key, value in options.items() for item in (key, str(value))]
    return get_training_config("axial", overrides=overrides, smoke_size=32)


@pytest.fixture
def tiny_training(shards, tmp_path, monkeypatch):
    import PedVINN.train as training

    cfg = config()
    weights = tmp_path / "weights"
    weights.mkdir()
    path = weights / "adult.pkl"
    torch.manual_seed(71)
    torch.save({"model_state": TinyVINN(cfg).state_dict(), "epoch": 68, "best_metric": 2.4}, path)
    monkeypatch.setattr(training, "build_model", TinyVINN)
    monkeypatch.setattr(training, "PRETRAINED", {"axial": (path.name, file_sha256(path))})
    return shards, weights


def checkpoint_path(output, result):
    return output / result["last_checkpoint"]


def test_configuration_requires_explicit_limits_and_preserves_architecture():
    with pytest.raises(ValueError):
        get_training_config("axial")
    cfg = config()
    assert cfg.is_frozen() and cfg.MODEL.MODEL_NAME == "FastSurferVINN"
    assert cfg.MODEL.NUM_CLASSES == 79 and cfg.MODEL.NUM_CHANNELS == 7
    assert cfg.TRAIN.EARLY_STOPPING_MODE == "max" and cfg.DATA.AUG == ["None"]
    with pytest.raises(ValueError):
        config(**{"MODEL.NUM_CLASSES": 2})
    for key, value in (
        ("OPTIMIZER.BASE_LR", 0.0),
        ("PEDVINN.MAX_SECONDS", -1.0),
        ("PEDVINN.MAX_STEPS", 0),
        ("TRAIN.EARLY_STOPPING_PATIENCE", -1),
        ("RNG_SEED", -1),
    ):
        with pytest.raises(ValueError):
            config(**{key: value})


def test_training_initializes_fresh_and_writes_best_and_resumable_states(tiny_training, tmp_path):
    data, weights = tiny_training
    output = tmp_path / "run"
    trainer = Trainer(config(), data, weights, output, "experiment")
    assert trainer.state.best_score is None and trainer.state.global_step == 0
    result = trainer.run()
    assert result["status"] == "stopped" and trainer.state.global_step == 4
    assert trainer.state.next_epoch == 2 and trainer.state.validation_count == 2
    assert trainer.state.best_score is not None
    assert (output / trainer.state.best_checkpoint).is_file()
    assert checkpoint_path(output, result).is_file()
    assert json.loads((output / "latest.json").read_text())["checkpoint"] == result["last_checkpoint"]
    assert trainer.state.sampler_state["epoch"] == 2
    assert trainer.state.sampler_state["committed_steps"] == 0


def test_invalid_scheduler_controls_are_rejected(tmp_path):
    cfg = config(**{"OPTIMIZER.LR_SCHEDULER": "step_lr"}).clone()
    cfg.defrost()
    cfg.OPTIMIZER.GAMMA = float("nan")
    path = tmp_path / "invalid.yaml"
    path.write_text(cfg.dump(), encoding="utf-8")
    with pytest.raises(ValueError):
        get_training_config("axial", config_file=path, smoke_size=32)


def test_final_epoch_forces_validation_outside_period(tiny_training, tmp_path):
    data, weights = tiny_training
    cfg = config(**{"PEDVINN.MAX_STEPS": 100, "PEDVINN.VALIDATE_EVERY": 3})
    trainer = Trainer(cfg, data, weights, tmp_path / "final-epoch", "final-epoch")
    result = trainer.run()
    assert result["reason"] == "max_epochs"
    assert trainer.state.validation_count == 1 and trainer.state.last_validation_step == 4


@pytest.mark.parametrize("pause_after", [1, 2])
@pytest.mark.parametrize("schedule", ["step_lr", "cosineWarmRestarts"])
def test_controlled_pause_resume_matches_uninterrupted_training(tiny_training, tmp_path, pause_after, schedule):
    data, weights = tiny_training
    cfg = config(**{"OPTIMIZER.LR_SCHEDULER": schedule, "OPTIMIZER.STEP_SIZE": 1})
    reference = Trainer(cfg, data, weights, tmp_path / "reference", "same-run")
    reference.run()
    output = tmp_path / "resumed"
    interrupted = Trainer(cfg, data, weights, output, "same-run")
    partial = interrupted.run(pause_after_steps=pause_after)
    assert partial["reason"] == "controlled_pause"
    assert interrupted.state.global_step == pause_after
    if pause_after == 2:
        assert interrupted.state.validation_count == 0  # End of training epoch, validation still pending.
    restored = Trainer(cfg, data, weights, output, "same-run", resume=checkpoint_path(output, partial))
    restored.run()
    assert restored.state.global_step == reference.state.global_step
    assert restored.state.best_score == reference.state.best_score
    assert restored.state.validation_count == reference.state.validation_count
    assert restored.state.bad_epochs == reference.state.bad_epochs
    assert restored.scheduler.state_dict() == reference.scheduler.state_dict()
    for name, value in reference.model.state_dict().items():
        assert torch.equal(value, restored.model.state_dict()[name])


def test_early_stopping_counts_non_improving_validation_events(tiny_training, tmp_path, monkeypatch):
    import PedVINN.train as training

    actual_validate = training.validate_plane

    def fixed_score(*args, **kwargs):
        report = actual_validate(*args, **kwargs)
        for person in report["participants"]:
            person["mean_dice"] = 0.5
        report["mean_dice"] = 0.5
        return report

    monkeypatch.setattr(training, "validate_plane", fixed_score)
    data, weights = tiny_training
    trainer = Trainer(
        config(**{"TRAIN.NUM_EPOCHS": 5, "PEDVINN.MAX_STEPS": 10, "TRAIN.EARLY_STOPPING_PATIENCE": 1}),
        data,
        weights,
        tmp_path / "early",
        "early",
    )
    result = trainer.run()
    assert result["reason"] == "early_stopping"
    assert trainer.state.global_step == 4 and trainer.state.validation_count == 2
    assert trainer.state.bad_epochs == 1


def test_step_cap_validates_partial_epoch_without_extra_optimization(tiny_training, tmp_path):
    data, weights = tiny_training
    trainer = Trainer(config(**{"PEDVINN.MAX_STEPS": 1}), data, weights, tmp_path / "cap", "cap")
    result = trainer.run()
    assert result["reason"] == "max_steps"
    assert trainer.state.global_step == 1 and trainer.state.validation_count == 1
    assert trainer.state.next_epoch == 0


def test_time_budget_stop_is_resumable_and_never_selects_partial_validation(tiny_training, tmp_path, monkeypatch):
    import PedVINN.train as training

    data, weights = tiny_training
    trainer = Trainer(config(), data, weights, tmp_path / "time", "time")
    ticks = iter([0.0] + [1000.0] * 30)
    monkeypatch.setattr(training, "perf_counter", lambda: next(ticks))
    result = trainer.run()
    assert result["reason"] == "max_seconds"
    assert trainer.state.best_score is None and trainer.state.global_step == 0
    assert checkpoint_path(tmp_path / "time", result).is_file()


def test_bad_training_loss_keeps_last_coherent_checkpoint(tiny_training, tmp_path, monkeypatch):
    data, weights = tiny_training
    output = tmp_path / "failed"
    trainer = Trainer(config(), data, weights, output, "failed")

    class NonfiniteLoss(torch.nn.Module):
        def forward(self, logits, labels, weights):
            loss = logits.sum() * float("nan")
            return loss, loss, loss

    trainer.loss_func = NonfiniteLoss()
    with pytest.raises(ValueError, match="finite"):
        trainer.run()
    latest = json.loads((output / "latest.json").read_text())
    checkpoint = torch.load(output / latest["checkpoint"], weights_only=False)
    assert checkpoint["training_state"]["global_step"] == 0
    assert not (output / ".training.lock").exists()
    assert trainer.state.best_score is None


def test_nonfinite_optimizer_update_does_not_publish_corrupt_state(tiny_training, tmp_path):
    data, weights = tiny_training
    output = tmp_path / "bad-update"
    trainer = Trainer(config(), data, weights, output, "bad-update")

    def broken_step():
        with torch.no_grad():
            next(trainer.model.parameters()).fill_(float("nan"))

    trainer.optimizer.step = broken_step
    with pytest.raises(ValueError, match="finite"):
        trainer.run()
    latest = json.loads((output / "latest.json").read_text())
    checkpoint = torch.load(output / latest["checkpoint"], weights_only=False)
    assert checkpoint["training_state"]["global_step"] == 0


def test_validation_failure_restarts_validation_without_repeating_optimizer_steps(tiny_training, tmp_path, monkeypatch):
    import PedVINN.train as training

    data, weights = tiny_training
    output = tmp_path / "bad-validation"
    original = training.validate_plane

    def invalid(*args, **kwargs):
        raise ValueError("invalid validation")

    monkeypatch.setattr(training, "validate_plane", invalid)
    with pytest.raises(ValueError, match="invalid validation"):
        Trainer(config(), data, weights, output, "validation").run()
    latest = json.loads((output / "latest.json").read_text())
    payload = torch.load(output / latest["checkpoint"], weights_only=False)
    assert payload["training_state"]["global_step"] == 2
    assert payload["training_state"]["validation_count"] == 0
    monkeypatch.setattr(training, "validate_plane", original)
    resumed = Trainer(config(), data, weights, output, "validation", resume=output / latest["checkpoint"])
    resumed.run()
    assert resumed.state.global_step == 4 and resumed.state.validation_count == 2


def test_time_limit_during_validation_keeps_score_unselected(tiny_training, tmp_path, monkeypatch):
    import PedVINN.train as training

    data, weights = tiny_training

    def interrupted(model, loader, device):
        next(iter(loader))
        raise training.TimeBudgetReached()

    monkeypatch.setattr(training, "validate_plane", interrupted)
    trainer = Trainer(config(), data, weights, tmp_path / "val-time", "val-time")
    result = trainer.run()
    assert result["reason"] == "max_seconds"
    assert trainer.state.global_step == 2 and trainer.state.best_score is None
    assert trainer.state.validation_count == 0


def test_run_lock_is_preserved_and_outputs_cannot_be_source_data(tiny_training, tmp_path):
    data, weights = tiny_training
    output = tmp_path / "locked"
    partial = Trainer(config(), data, weights, output, "locked").run(pause_after_steps=1)
    lock = output / ".training.lock"
    lock.write_text("other-process")
    with pytest.raises(FileExistsError):
        Trainer(config(), data, weights, output, "locked", resume=checkpoint_path(output, partial)).run()
    assert lock.read_text() == "other-process"
    with pytest.raises(ValueError):
        Trainer(config(), data, weights, data / "wrong-output", "wrong")


def test_resume_requires_same_run_and_intact_best_artifact(tiny_training, tmp_path):
    data, weights = tiny_training
    output = tmp_path / "identity"
    trainer = Trainer(config(), data, weights, output, "identity")
    partial = trainer.run(pause_after_steps=3)
    path = checkpoint_path(output, partial)
    with pytest.raises(ValueError):
        Trainer(config(), data, weights, output, "different", resume=path)
    with pytest.raises(ValueError):
        Trainer(config(**{"OPTIMIZER.BASE_LR": 0.002}), data, weights, output, "identity", resume=path)
    (output / trainer.state.best_checkpoint).write_bytes(b"broken")
    with pytest.raises(ValueError, match="best"):
        Trainer(config(), data, weights, output, "identity", resume=path)


def test_checkpoint_supports_explicit_no_scheduler(tmp_path):
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    path = tmp_path / "none.pt"
    state = TrainingState()
    save_resume(path, model, optimizer, None, state, {"run": "none"})
    assert asdict(load_resume(path, model, optimizer, None, {"run": "none"})) == asdict(state)


def test_cli_runs_the_programmatic_pipeline_and_rejects_existing_outputs(tiny_training, tmp_path):
    data, weights = tiny_training
    settings = tmp_path / "training.yaml"
    settings.write_text(config().dump(), encoding="utf-8")
    args = [
        "--plane",
        "axial",
        "--cfg",
        str(settings),
        "--data-root",
        str(data),
        "--weights-root",
        str(weights),
        "--output-dir",
        str(tmp_path / "cli"),
        "--run-id",
        "cli",
        "--smoke-size",
        "32",
        "--threads",
        "2",
    ]
    assert main(args) == 0
    assert main(args) == 1  # Fresh runs never overwrite an existing experiment.
