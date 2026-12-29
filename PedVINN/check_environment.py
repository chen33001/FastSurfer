"""Verify official VINN weights, synthetic optimization, and experiment checkpoint I/O."""

import argparse
import json
import platform
import random
import subprocess
from dataclasses import asdict
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from FastSurferCNN.models.losses import get_loss_func
from FastSurferCNN.models.networks import build_model
from FastSurferCNN.utils import logging
from PedVINN.config.defaults import CONFIG_ROOT, PLANES, load_config
from PedVINN.data_loader.data_utils import file_sha256
from PedVINN.utils.checkpoint import PRETRAINED, initialize_pretrained, load_resume, save_resume

LOGGER = logging.get_logger(__name__)
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def runtime_info(device: torch.device) -> dict:
    """Record observed software and GPU properties without contacting AWS metadata."""
    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "device": str(device),
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        info.update(
            gpu_name=props.name,
            gpu_memory_bytes=props.total_memory,
            compute_capability=list(torch.cuda.get_device_capability(device)),
        )
    return info


def check_plane(plane: str, weights_root: Path, output: Path, device: torch.device, size: int, seed: int) -> dict:
    """Check one unchanged VINN with a synthetic batch and the upstream combined loss."""
    started = perf_counter()
    cfg = load_config(plane, smoke_size=None if size == 256 else size)
    output.mkdir()
    config_text = cfg.dump()
    (output / "config.yaml").write_text(config_text, encoding="utf-8")
    filename, checksum = PRETRAINED[plane]
    weight_path = weights_root / filename
    model = build_model(cfg).to(device)
    state = initialize_pretrained(model, weight_path, checksum)
    initial_state = asdict(state)
    # These are disposable smoke-test settings, not the formal fine-tuning schedule.
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.9)
    image = torch.rand(1, cfg.MODEL.NUM_CHANNELS, size, size, device=device)
    target = torch.randint(cfg.MODEL.NUM_CLASSES, (1, size, size), device=device)
    scales = torch.ones(1, 2)  # Upstream interpolation uses CPU scale metadata.
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(image, scales)
    if tuple(logits.shape) != (1, cfg.MODEL.NUM_CLASSES, size, size):
        raise ValueError(f"Unexpected logits shape: {tuple(logits.shape)}")
    loss, dice, ce = get_loss_func(cfg)(logits, target, torch.ones_like(target, dtype=torch.float32))
    if not torch.isfinite(loss):
        raise ValueError("Non-finite synthetic loss")
    loss.backward()
    gradients = [param.grad for param in model.parameters() if param.requires_grad]
    if not gradients or any(grad is None or not torch.isfinite(grad).all() for grad in gradients):
        raise ValueError("Missing or non-finite model gradients")
    probe = next(model.parameters())
    before = probe.detach().clone()
    optimizer.step()
    scheduler.step()
    if torch.equal(before, probe):
        raise ValueError("Synthetic optimizer step did not update model parameters")
    state.next_epoch = state.global_step = 1
    state.sampler_state = {"kind": "synthetic", "seed": seed, "completed_steps": 1}
    identity = {"kind": "smoke_only", "plane": plane, "config": config_text, "pretrained_sha256": checksum}
    checkpoint = output / "smoke_training_state.pt"
    save_resume(checkpoint, model, optimizer, scheduler, state, identity)
    # Deliberately perturb weights, then prove restoration recovers the output.
    model.eval()
    with torch.no_grad():
        expected_logits = model(image, scales).clone()
        probe.add_(1)
    restored = load_resume(checkpoint, model, optimizer, scheduler, identity)
    with torch.no_grad():
        actual_logits = model(image, scales)
    equal = restored == state and torch.allclose(expected_logits, actual_logits, rtol=1e-5, atol=1e-6)
    if not equal:
        raise ValueError("Checkpoint reload changed state or predictions")
    return {
        "plane": plane,
        "pretrained_path": str(weight_path),
        "sha256": checksum,
        "source_config_sha256": file_sha256(CONFIG_ROOT / f"FastSurferVINN_{plane}.yaml"),
        "parameter_count": sum(param.numel() for param in model.parameters()),
        "logits_shape": list(logits.shape),
        "initial_state": initial_state,
        "loss": float(loss.detach()),
        "dice_loss": float(dice.detach()),
        "cross_entropy": float(ce.detach()),
        "finite_gradients": True,
        "parameters_updated": True,
        "resume_equal": equal,
        "checkpoint_sha256": file_sha256(checkpoint),
        "seconds": perf_counter() - started,
    }


def run_check(
    weights_root: Path,
    output_dir: Path,
    device: str = "cuda:0",
    size: int = 256,
    seed: int = 1,
    ami_id: str | None = None,
) -> dict:
    """Run all planes sequentially; outputs stay external and never replace weights."""
    weights_root, output_dir = Path(weights_root).resolve(), Path(output_dir).resolve()
    if output_dir.is_relative_to(REPOSITORY_ROOT):
        raise ValueError("Reports and checkpoints must be outside the repository")
    if output_dir.is_relative_to(weights_root) or weights_root.is_relative_to(output_dir):
        raise ValueError("Output directory must be separate from pretrained weights")
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    if size not in (32, 256):
        raise ValueError("Use size 256 for original geometry or 32 for a reduced smoke test")
    if device not in ("cpu", "cuda:0"):
        raise ValueError("Device must be cpu or cuda:0; select one GPU with CUDA_VISIBLE_DEVICES")
    selected = torch.device(device)
    if selected.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable; no CPU fallback")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if selected.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    output_dir.mkdir(parents=True)
    info = runtime_info(selected)
    report = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "status": "running",
        "validation_scope": "synthetic_cuda" if selected.type == "cuda" else "synthetic_cpu",
        "h100_validated": False,
        "runtime": info,
        "ami_id": ami_id,
        "size": size,
        "seed": seed,
        "planes": [],
    }
    packages = sorted(f"{dist.metadata['Name']}=={dist.version}" for dist in metadata.distributions())
    (output_dir / "packages.txt").write_text("\n".join(packages) + "\n", encoding="utf-8")
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPOSITORY_ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()
    report["source_revision"] = revision
    source_files = [
        Path(__file__).resolve(),
        REPOSITORY_ROOT / "PedVINN/config/defaults.py",
        REPOSITORY_ROOT / "PedVINN/utils/checkpoint.py",
        REPOSITORY_ROOT / "FastSurferCNN/config/defaults.py",
        REPOSITORY_ROOT / "FastSurferCNN/models/networks.py",
        REPOSITORY_ROOT / "FastSurferCNN/models/sub_module.py",
        REPOSITORY_ROOT / "FastSurferCNN/models/interpolation_layer.py",
        REPOSITORY_ROOT / "FastSurferCNN/models/losses.py",
    ]
    report["source_files_sha256"] = {
        path.relative_to(REPOSITORY_ROOT).as_posix(): file_sha256(path) for path in source_files
    }
    try:
        for plane in PLANES:
            LOGGER.info("Checking %s on %s at %s x %s", plane, selected, size, size)
            report["planes"].append(check_plane(plane, weights_root, output_dir / plane, selected, size, seed))
        report["status"] = "passed"
        report["h100_validated"] = selected.type == "cuda" and "H100" in info.get("gpu_name", "") and size == 256
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        report.update(status="failed", error=str(exc))
        LOGGER.error("Environment check failed: %s", exc)
    (output_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    """Expose the smoke check without invoking training data or inference."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument("--size", type=int, choices=(32, 256), default=256)
    parser.add_argument("--seed", type=int, default=1, help="Synthetic-check seed, not a formal experiment decision")
    parser.add_argument("--threads", type=int, default=2, help="CPU intra-op threads for this process")
    parser.add_argument("--ami-id", help="Actual region-specific AMI ID, supplied after AWS launch")
    args = parser.parse_args(argv)
    logging.setup_logging()
    try:
        if args.threads < 1:
            raise ValueError("Threads must be positive")
        torch.set_num_threads(args.threads)
        report = run_check(args.weights_root, args.output_dir, args.device, args.size, args.seed, args.ami_id)
        return 0 if report["status"] == "passed" else 1
    except (OSError, ValueError, RuntimeError) as exc:
        LOGGER.error("Environment check failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
