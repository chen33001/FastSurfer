"""Run one VINN plane with explicit fine-tuning settings and resumable boundaries."""

import argparse
from pathlib import Path

import torch

from FastSurferCNN.utils import logging
from PedVINN.config.defaults import PLANES
from PedVINN.config.training import get_training_config
from PedVINN.train import Trainer


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plane", choices=PLANES, required=True)
    parser.add_argument("--cfg", type=Path)
    for name in ("data-root", "weights-root", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--smoke-size", type=int, choices=(32,), help="Synthetic integration geometry only")
    parser.add_argument("--pause-after-steps", type=int)
    parser.add_argument("--threads", type=int, default=2)
    options = {
        "batch-size": (int, "TRAIN.BATCH_SIZE"),
        "epochs": (int, "TRAIN.NUM_EPOCHS"),
        "steps-per-epoch": (int, "TRAIN.NUM_STEPS"),
        "val-batch-size": (int, "TEST.BATCH_SIZE"),
        "lr": (float, "OPTIMIZER.BASE_LR"),
        "seed": (int, "RNG_SEED"),
        "max-steps": (int, "PEDVINN.MAX_STEPS"),
        "max-seconds": (float, "PEDVINN.MAX_SECONDS"),
        "patience": (int, "TRAIN.EARLY_STOPPING_PATIENCE"),
        "validate-every": (int, "PEDVINN.VALIDATE_EVERY"),
        "checkpoint-steps": (int, "PEDVINN.CHECKPOINT_STEPS"),
        "workers": (int, "DATA_LOADER.NUM_WORKERS"),
        "device": (str, "PEDVINN.DEVICE"),
        "optimizer": (str, "OPTIMIZER.OPTIMIZING_METHOD"),
        "scheduler": (str, "OPTIMIZER.LR_SCHEDULER"),
    }
    for name, (kind, _) in options.items():
        parser.add_argument("--" + name, type=kind)
    args = parser.parse_args(argv)
    logging.setup_logging()
    try:
        if args.threads <= 0:
            raise ValueError("CPU threads must be positive")
        torch.set_num_threads(args.threads)
        overrides = [
            item
            for name, (_, key) in options.items()
            if getattr(args, name.replace("-", "_")) is not None
            for item in (key, str(getattr(args, name.replace("-", "_"))))
        ]
        cfg = get_training_config(args.plane, args.cfg, overrides, args.smoke_size)
        trainer = Trainer(cfg, args.data_root, args.weights_root, args.output_dir, args.run_id, resume=args.resume)
        trainer.run(pause_after_steps=args.pause_after_steps)
        return 0
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        logging.get_logger(__name__).error("Training failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
