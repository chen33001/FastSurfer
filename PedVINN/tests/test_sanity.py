"""Runtime-entry behavior with tiny injected models and synthetic inputs only."""

import json
from pathlib import Path

import pytest
import torch

from PedVINN import check_environment
from PedVINN.data_loader.data_utils import file_sha256


class TinyVINN(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.conv = torch.nn.Conv2d(7, cfg.MODEL.NUM_CLASSES, 1)

    def forward(self, image, scale):
        return self.conv(image)


@pytest.fixture
def tiny_weights(tmp_path, monkeypatch):
    root = tmp_path / "weights"
    root.mkdir()
    entries = {}
    for plane in check_environment.PLANES:
        path = root / f"{plane}.pkl"
        model = TinyVINN(check_environment.load_config(plane))
        torch.save({"model_state": model.state_dict(), "epoch": 68, "best_metric": 2.4}, path)
        entries[plane] = (path.name, file_sha256(path))
    monkeypatch.setattr(check_environment, "PRETRAINED", entries)
    monkeypatch.setattr(check_environment, "build_model", TinyVINN)
    return root


def test_all_planes_run_backward_and_checkpoint_roundtrip(tiny_weights, tmp_path):
    output = tmp_path / "check"
    report = check_environment.run_check(tiny_weights, output, device="cpu", size=32)
    assert report["status"] == "passed"
    assert report["validation_scope"] == "synthetic_cpu"
    assert report["h100_validated"] is False
    assert len(report["planes"]) == 3
    for plane in report["planes"]:
        assert plane["finite_gradients"] and plane["resume_equal"]
        assert plane["initial_state"]["next_epoch"] == 0
        assert (output / plane["plane"] / "smoke_training_state.pt").is_file()
    assert json.loads((output / "summary.json").read_text())["status"] == "passed"
    assert (output / "packages.txt").is_file()


def test_failed_weight_check_writes_failure_and_cli_exits_nonzero(tiny_weights, tmp_path):
    (tiny_weights / "axial.pkl").write_bytes(b"corrupt")
    output = tmp_path / "failed"
    code = check_environment.main(
        ["--weights-root", str(tiny_weights), "--output-dir", str(output), "--device", "cpu", "--size", "32"]
    )
    assert code == 1
    report = json.loads((output / "summary.json").read_text())
    assert report["status"] == "failed"
    assert "checksum" in report["error"]


@pytest.mark.parametrize("kind", ["repository", "weights", "existing", "size", "device"])
def test_rejects_unsafe_output_and_invalid_execution_options(tiny_weights, tmp_path, kind):
    output = tmp_path / "check"
    device, size = "cpu", 32
    if kind == "repository":
        output = Path(__file__).parents[1] / "generated"
    elif kind == "weights":
        output = tiny_weights / "check"
    elif kind == "existing":
        output.mkdir()
    elif kind == "size":
        size = 17
    else:
        device = "unknown"
    with pytest.raises((ValueError, FileExistsError, RuntimeError)):
        check_environment.run_check(tiny_weights, output, device=device, size=size)


def test_cuda_request_does_not_fall_back_to_cpu(tiny_weights, tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="CUDA"):
        check_environment.run_check(tiny_weights, tmp_path / "check", device="cuda:0", size=32)
