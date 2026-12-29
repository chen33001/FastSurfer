"""Generate traceable development HDF5 files from a validated external manifest."""

import argparse
from pathlib import Path

from FastSurferCNN.utils import logging
from PedVINN.data_loader.preprocessing import run_preprocessing

LOGGER = logging.get_logger(__name__)


def main(argv: list[str] | None = None) -> int:
    """Require explicit pilot selection or explicit full development preprocessing."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--subject", action="append", metavar="DATASET:PARTICIPANT")
    scope.add_argument("--all-development", action="store_true")
    parser.add_argument("--blank-threshold", type=int, default=50)
    args = parser.parse_args(argv)
    logging.setup_logging()
    try:
        report = run_preprocessing(args.manifest, args.output_dir, args.subject, args.blank_threshold)
        LOGGER.info(
            "Preprocessing %s: %s/%s references; %s samples; %.2f seconds",
            report["status"],
            report["completed_references"],
            report["selected_references"],
            report["total_samples"],
            report["seconds"],
        )
        return 0 if report["status"] == "passed" else 1
    except (OSError, ValueError) as exc:
        LOGGER.error("Preprocessing failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
