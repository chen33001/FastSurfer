"""Separate adult weight initialization from an identified PedVINN experiment resume."""

import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from PedVINN.data_loader.data_utils import file_sha256

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
PRETRAINED = {
    "axial": ("aparc_vinn_axial_v2.0.0.pkl", "81ab25ccbfc432cc41fb6089d11ff2a45b5a88e659092096cb1e067269f806b8"),
    "coronal": ("aparc_vinn_coronal_v2.0.0.pkl", "73813957e83ec99d2c4e22f7854308916ec276d66ab7ed8ef8bf3998ba05e289"),
    "sagittal": ("aparc_vinn_sagittal_v2.0.0.pkl", "edae6262d69526fea39a019f2dfd8df75eb705f8f025b9b97166e3e17b917414"),
}


@dataclass
class TrainingState:
    """Progress in the new experiment; adult epoch and score are never inherited."""

    next_epoch: int = 0
    global_step: int = 0
    best_score: float | None = None
    bad_epochs: int = 0
    sampler_state: dict = field(default_factory=dict)
    elapsed_seconds: float = 0.0
    validation_count: int = 0
    last_validation_step: int = -1
    best_checkpoint: str | None = None
    best_checkpoint_sha256: str | None = None


def initialize_pretrained(model: torch.nn.Module, path: Path, expected_sha256: str) -> TrainingState:
    """Strictly load verified adult model weights, ignoring all adult training state."""
    if file_sha256(Path(path)) != expected_sha256:
        raise ValueError(f"Pretrained checkpoint checksum mismatch: {path}")
    # Official legacy checkpoints contain training metadata; only verified files reach this loader.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    return TrainingState()


def save_resume(path, model, optimizer, scheduler, state: TrainingState, identity: dict) -> None:
    """Save a new external checkpoint with experiment identity and RNG/sampler state.

    Call at a completed step/epoch boundary. Sampler state is caller supplied; a future
    loader must restore its position before creating workers or drawing new samples.
    """
    path = Path(path).resolve()
    if path.is_relative_to(REPOSITORY_ROOT):
        raise ValueError("Checkpoints must be outside the repository")
    if not identity:
        raise ValueError("Experiment identity must not be empty")
    payload = {
        "format": "PedVINN.training.v1",
        "identity": identity,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": None if scheduler is None else scheduler.state_dict(),
        "optimizer_class": type(optimizer).__qualname__,
        "scheduler_class": type(scheduler).__qualname__,
        "training_state": asdict(state),
        "rng_state": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        torch.save(payload, handle)


def load_resume(path, model, optimizer, scheduler, expected_identity: dict) -> TrainingState:
    """Restore only a trusted local PedVINN checkpoint from the same experiment.

    Resume checkpoints include Python/NumPy RNG objects and must not come from an
    untrusted source. A restore error is fatal; discard partially restored objects.
    Exact numerical continuation across different hardware is not guaranteed.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("format") != "PedVINN.training.v1":
        raise ValueError("Not a PedVINN experiment checkpoint")
    if not expected_identity or checkpoint["identity"] != expected_identity:
        raise ValueError("Resume experiment identity mismatch")
    if (checkpoint["optimizer_class"], checkpoint["scheduler_class"]) != (
        type(optimizer).__qualname__,
        type(scheduler).__qualname__,
    ):
        raise ValueError("Resume optimizer or scheduler class mismatch")
    rng = checkpoint["rng_state"]
    if rng["cuda"] and (not torch.cuda.is_available() or len(rng["cuda"]) != torch.cuda.device_count()):
        raise ValueError("Resume CUDA device count mismatch")
    state = TrainingState(**checkpoint["training_state"])
    model.load_state_dict(checkpoint["model_state"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer_state"])
    if scheduler is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state"])
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if rng["cuda"]:
        torch.cuda.set_rng_state_all(rng["cuda"])
    return state
