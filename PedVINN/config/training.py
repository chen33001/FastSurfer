"""Explicit training controls layered onto the original plane YACS configuration."""

import math

from yacs.config import CfgNode as CN

from PedVINN.config.defaults import load_config


def get_training_config(plane, config_file=None, overrides=None, smoke_size=None):
    """Require experiment limits and optimization choices; never inherit adult epochs/LR."""
    original = load_config(plane, smoke_size)
    cfg = original.clone()
    cfg.defrost()
    cfg.TRAIN.BATCH_SIZE = cfg.TRAIN.NUM_EPOCHS = cfg.TRAIN.NUM_STEPS = -1
    cfg.TRAIN.EARLY_STOPPING_PATIENCE = -1
    cfg.TRAIN.FINE_TUNE = True
    cfg.TRAIN.EARLY_STOPPING_MODE = "max"
    cfg.TRAIN.EARLY_STOPPING_WAIT = 0
    cfg.TRAIN.EARLY_STOPPING_DELTA = 0.0
    cfg.TEST.BATCH_SIZE = -1
    cfg.RNG_SEED = -1
    cfg.OPTIMIZER.BASE_LR = -1.0
    cfg.OPTIMIZER.OPTIMIZING_METHOD = ""
    cfg.OPTIMIZER.LR_SCHEDULER = ""
    cfg.DATA.PATH_HDF5_TRAIN = cfg.DATA.PATH_HDF5_VAL = ""
    cfg.DATA.AUG = ["None"]
    cfg.DATA_LOADER.NUM_WORKERS = 0
    cfg.DATA_LOADER.PIN_MEMORY = False
    cfg.PEDVINN = CN()
    cfg.PEDVINN.DEVICE = "cuda:0"
    cfg.PEDVINN.MAX_STEPS = -1
    cfg.PEDVINN.MAX_SECONDS = -1.0
    cfg.PEDVINN.VALIDATE_EVERY = 1
    cfg.PEDVINN.CHECKPOINT_STEPS = 1
    if config_file:
        cfg.merge_from_file(str(config_file))
    if overrides:
        cfg.merge_from_list(overrides)
    if (
        dict(cfg.MODEL) != dict(original.MODEL)
        or cfg.DATA.PLANE != plane
        or cfg.DATA.PADDED_SIZE != original.DATA.PADDED_SIZE
        or cfg.DATA.AUG != ["None"]
    ):
        raise ValueError("Preserve the original VINN architecture/geometry and current deterministic data transforms")
    for value in (
        cfg.TRAIN.BATCH_SIZE,
        cfg.TRAIN.NUM_EPOCHS,
        cfg.TRAIN.NUM_STEPS,
        cfg.TEST.BATCH_SIZE,
        cfg.PEDVINN.MAX_STEPS,
        cfg.PEDVINN.VALIDATE_EVERY,
        cfg.PEDVINN.CHECKPOINT_STEPS,
    ):
        if type(value) is not int or value <= 0:
            raise ValueError("Explicit positive batch sizes, epochs, steps and limits are required")
    if (
        type(cfg.RNG_SEED) is not int
        or not 0 <= cfg.RNG_SEED < 2**32
        or type(cfg.TRAIN.EARLY_STOPPING_PATIENCE) is not int
        or cfg.TRAIN.EARLY_STOPPING_PATIENCE < 0
        or type(cfg.DATA_LOADER.NUM_WORKERS) is not int
        or cfg.DATA_LOADER.NUM_WORKERS < 0
    ):
        raise ValueError("Set a uint32 seed, nonnegative patience and worker count")
    for value in (cfg.OPTIMIZER.BASE_LR, cfg.PEDVINN.MAX_SECONDS):
        if not math.isfinite(value) or value <= 0:
            raise ValueError("Explicit positive learning rate and time budget are required")
    if not math.isfinite(cfg.OPTIMIZER.WEIGHT_DECAY) or cfg.OPTIMIZER.WEIGHT_DECAY < 0:
        raise ValueError("Weight decay must be finite and nonnegative")
    if cfg.OPTIMIZER.OPTIMIZING_METHOD not in ("adamW", "adam", "sgd"):
        raise ValueError("Choose adamW, adam or sgd explicitly")
    if cfg.OPTIMIZER.LR_SCHEDULER not in ("NoScheduler", "step_lr", "cosineWarmRestarts"):
        raise ValueError("Choose NoScheduler, step_lr or cosineWarmRestarts explicitly")
    if (
        cfg.TRAIN.EARLY_STOPPING_MODE != "max"
        or cfg.TRAIN.EARLY_STOPPING_DELTA != 0
        or cfg.TRAIN.EARLY_STOPPING_WAIT != 0
    ):
        raise ValueError("Selection uses strict Dice improvement from the first validation")
    if cfg.OPTIMIZER.LR_SCHEDULER == "step_lr" and (
        type(cfg.OPTIMIZER.STEP_SIZE) is not int
        or cfg.OPTIMIZER.STEP_SIZE <= 0
        or not math.isfinite(cfg.OPTIMIZER.GAMMA)
        or cfg.OPTIMIZER.GAMMA <= 0
    ):
        raise ValueError("Invalid StepLR schedule")
    if cfg.OPTIMIZER.LR_SCHEDULER == "cosineWarmRestarts" and (
        type(cfg.OPTIMIZER.T_ZERO) is not int
        or cfg.OPTIMIZER.T_ZERO <= 0
        or type(cfg.OPTIMIZER.T_MULT) is not int
        or cfg.OPTIMIZER.T_MULT < 1
        or not math.isfinite(cfg.OPTIMIZER.ETA_MIN)
        or not 0 <= cfg.OPTIMIZER.ETA_MIN <= cfg.OPTIMIZER.BASE_LR
    ):
        raise ValueError("Invalid cosine restart schedule")
    cfg.TRAIN.EARLY_STOPPING = cfg.TRAIN.EARLY_STOPPING_PATIENCE > 0
    cfg.freeze()
    return cfg
