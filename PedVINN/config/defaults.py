"""Reuse upstream YACS defaults and the original plane configurations."""

from pathlib import Path

from FastSurferCNN.config.defaults import get_cfg_defaults

PLANES = ("axial", "coronal", "sagittal")
CONFIG_ROOT = Path(__file__).resolve().parents[2] / "FastSurferCNN/config"


def load_config(plane: str, smoke_size: int | None = None):
    """Load a frozen original config, optionally reducing only smoke-test geometry."""
    if plane not in PLANES:
        raise ValueError(f"Unknown plane: {plane}")
    cfg = get_cfg_defaults()
    cfg.merge_from_file(str(CONFIG_ROOT / f"FastSurferVINN_{plane}.yaml"))
    if smoke_size is not None:
        if smoke_size < 32 or smoke_size % 16:
            raise ValueError("Smoke size must be at least 32 and divisible by 16")
        cfg.MODEL.HEIGHT = cfg.MODEL.WIDTH = smoke_size
        cfg.MODEL.OUT_TENSOR_HEIGHT = cfg.MODEL.OUT_TENSOR_WIDTH = smoke_size
        cfg.DATA.PADDED_SIZE = smoke_size
    cfg.freeze()
    return cfg
