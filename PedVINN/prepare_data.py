"""Build an external PedVINN manifest after first-reference and geometry checks."""

import argparse
import csv
import json
from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from FastSurferCNN.utils import logging
from PedVINN.data_loader.data_utils import file_sha256, validate_scans
from PedVINN.data_loader.manifest import build_manifest, manifest_sources, normalize_split

LOGGER = logging.get_logger(__name__)
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def write_rows(path: Path, rows: list[dict], fields: list[str]) -> None:
    """Write an Excel-compatible UTF-8 CSV, including headers for empty outputs."""
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def prepare_data(
    data_root: Path,
    exclusions_csv: Path,
    output_dir: Path,
    manifest_paths: dict[str, Path] | None = None,
    expected_counts: dict[str, int] | None = None,
    hash_images: bool = True,
) -> dict:
    """Write diagnostic accounting and publish a training manifest only on success."""
    data_root, output_dir = Path(data_root).resolve(), Path(output_dir).resolve()
    if output_dir.is_relative_to(REPOSITORY_ROOT):
        raise ValueError("Participant reports must be outside the repository")
    if output_dir.is_relative_to(data_root) or data_root.is_relative_to(output_dir):
        raise ValueError("Output directory must be separate from source data")
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists; choose a new location: {output_dir}")
    expected = {}
    for key, value in (expected_counts or {}).items():
        split = normalize_split(key)
        if split in expected:
            raise ValueError(f"Duplicate normalized split count: {split}")
        expected[split] = value
    if any(not isinstance(value, int) or value < 0 for value in expected.values()):
        raise ValueError("Expected counts must be nonnegative integers")
    records = build_manifest(data_root, exclusions_csv, manifest_paths)
    results = validate_scans(records, hash_images=hash_images)
    counts = Counter(result.status for result in results)
    split_counts = Counter(result.scan.split for result in results if result.status == "valid")
    errors = [f"{counts['invalid']} selected references failed validation"] if counts["invalid"] else []
    errors.extend(
        f"Expected {wanted} {split} records, found {split_counts[split]}"
        for split, wanted in expected.items()
        if split_counts[split] != wanted
    )
    sources = manifest_sources(data_root, manifest_paths)
    report = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "data_root": str(data_root),
        "counts": {key: counts[key] for key in ("valid", "excluded", "invalid")},
        "selected_references": len(records),
        "included_by_split": dict(sorted(split_counts.items())),
        "expected_counts": expected,
        "errors": errors,
        "image_byte_hashes_checked": hash_images,
        "scope": (
            "Selected first-reference paths, fixed exclusions, 1 mm geometry/header validation "
            "and optional byte-identical orig checks; not anatomical or full-voxel QC"
        ),
        "sources": {name: {"path": str(path), "sha256": file_sha256(path)} for name, path in sources.items()},
        "exclusions": {"path": str(Path(exclusions_csv).resolve()), "sha256": file_sha256(Path(exclusions_csv))},
    }
    all_rows = []
    for result in results:
        row = {key: str(value) for key, value in asdict(result.scan).items()}
        row.update(status=result.status, issues="; ".join(result.issues), image_sha256=result.image_sha256)
        all_rows.append(row)
    output_dir.mkdir(parents=True, exist_ok=False)
    fields = list(all_rows[0])
    write_rows(output_dir / "validation.csv", all_rows, fields)
    if not errors:
        write_rows(output_dir / "manifest.csv", [row for row in all_rows if row["status"] == "valid"], fields)
    (output_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def parse_assignments(values: list[str], integer: bool = False) -> dict:
    """Parse explicit CLI overrides without accepting duplicate keys."""
    result = {}
    for value in values:
        key, separator, item = value.partition("=")
        if not separator or not key or not item or key in result:
            raise ValueError(f"Expected a unique NAME=VALUE assignment: {value!r}")
        result[key] = int(item) if integer else Path(item)
    return result


def make_parser() -> argparse.ArgumentParser:
    """Create the thin argparse entry point used from the repository checkout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root", required=True, type=Path, help="External directory containing raw/ and freesurfer/"
    )
    parser.add_argument("--exclusions", required=True, type=Path, help="Fixed excluded-reference CSV")
    parser.add_argument(
        "--output-dir", required=True, type=Path, help="New external report directory; never overwritten"
    )
    parser.add_argument(
        "--manifest",
        action="append",
        default=[],
        metavar="DATASET=CSV",
        help="Override source manifests; if supplied, only these sources are used",
    )
    parser.add_argument("--expect", nargs="+", default=[], metavar="SPLIT=COUNT", help="Assert included split counts")
    parser.add_argument("--skip-image-hash", action="store_true", help="Skip byte-identical orig.mgz detection")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Return nonzero on invalid data; never publish a partial training manifest."""
    parser = make_parser()
    args = parser.parse_args(argv)
    logging.setup_logging()
    try:
        report = prepare_data(
            args.data_root,
            args.exclusions,
            args.output_dir,
            parse_assignments(args.manifest) if args.manifest else None,
            parse_assignments(args.expect, integer=True),
            not args.skip_image_hash,
        )
    except (OSError, ValueError) as exc:
        LOGGER.error("Data preparation failed: %s", exc)
        return 1
    LOGGER.info(
        "Selected: %s; outcomes: %s; included by split: %s",
        report["selected_references"],
        report["counts"],
        report["included_by_split"],
    )
    for error in report["errors"]:
        LOGGER.error(error)
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
