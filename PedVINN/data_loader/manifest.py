"""Resolve existing first-reference manifests without repartitioning data."""

import csv
import re
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath

DATASETS = {
    "ds000228": ("ds000228_split", "participant_manifest.csv"),
    "ds003604": ("ds003604-1.0.7_split", "participant_manifest.csv"),
    "calgary": ("calgary", "selected_manifest.csv"),
}
SPLITS = {
    "train": "training",
    "training": "training",
    "val": "validation",
    "validation": "validation",
    "test": "test",
    "independent_test_candidate": "test",
    "calgary_independent": "test",
}


@dataclass(frozen=True)
class ScanRecord:
    """One participant's preselected reference and same-grid FreeSurfer inputs."""

    dataset: str
    split: str
    participant: str
    scan_id: str
    raw_image: Path
    image_path: Path
    label_path: Path
    nocc_path: Path
    exclusion_reason: str = ""


def normalize_split(value: str) -> str:
    """Map existing split names to fixed study roles."""
    try:
        return SPLITS[value.strip().lower()]
    except KeyError:
        raise ValueError(f"Unknown split: {value!r}") from None


def normalize_participant(value: str) -> str:
    """Normalize numeric Calgary IDs without merging IDs across sources."""
    value = value.strip()
    value = value if value.startswith("sub-") else f"sub-{value}"
    if not re.fullmatch(r"sub-[A-Za-z0-9][A-Za-z0-9_-]*", value):
        raise ValueError(f"Invalid participant ID: {value!r}")
    return value


def read_rows(path: Path, required: set[str], allow_empty: bool = False) -> list[dict[str, str]]:
    """Read a CSV and reject ambiguous headers or malformed required fields."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        headers = reader.fieldnames or []
        if len(headers) != len(set(headers)):
            raise ValueError(f"Duplicate CSV columns in {path}")
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing required columns in {path}: {sorted(required)}")
        rows = list(reader)
    if not rows and not allow_empty:
        raise ValueError(f"Manifest is empty: {path}")
    for number, row in enumerate(rows, start=2):
        if None in row or any(not isinstance(row.get(key), str) or not row[key].strip() for key in required):
            raise ValueError(f"Malformed required columns at {path}:{number}")
    return rows


def manifest_sources(data_root: Path, overrides: dict[str, Path] | None = None) -> dict[str, Path]:
    """Use configured sources, or the existing three-dataset directory layout."""
    sources = (
        overrides
        if overrides is not None
        else {name: data_root / "raw" / folder / filename for name, (folder, filename) in DATASETS.items()}
    )
    if not sources or set(sources) - DATASETS.keys():
        raise ValueError("Manifest sources must name known PedVINN datasets")
    return {name: Path(path).resolve() for name, path in sources.items()}


def reference_scan(data_root: Path, dataset: str, row: dict[str, str]) -> ScanRecord:
    """Rebase the manifest's explicit reference path onto the current data root."""
    participant = normalize_participant(row["participant"])
    split = normalize_split(row["split"])
    aliases = {dataset} | ({"calgary_old", "calgary_new_only"} if dataset == "calgary" else set())
    if "dataset" in row and row["dataset"] not in aliases:
        raise ValueError(f"Conflicting dataset metadata for {participant}")
    reference = (row.get("copied_image") or row["image"]) if dataset == "calgary" else row["image"]
    parts = PurePosixPath(reference.replace("\\", "/")).parts
    if ".." in parts or parts.count(participant) != 1:
        raise ValueError(f"Unsafe or mismatched reference path for participant {participant}")
    if any(SPLITS[part.lower()] != split for part in parts[: parts.index(participant)] if part.lower() in SPLITS):
        raise ValueError(f"Conflicting split in reference path for {participant}")
    relative = PurePosixPath(*parts[parts.index(participant) :])
    if relative.parent.name != "anat" or not relative.name.lower().endswith((".nii", ".nii.gz")):
        raise ValueError(f"Reference must be a NIfTI image in anat for participant {participant}")
    folder = (
        "calgary_independent"
        if split == "test" and dataset == "calgary"
        else {
            "training": "training",
            "validation": "validation",
            "test": "independent_test_candidate",
        }[split]
    )
    raw_root = (data_root / "raw" / DATASETS[dataset][0] / folder).resolve()
    raw_image = raw_root.joinpath(*relative.parts).resolve()
    if not raw_image.is_relative_to(raw_root):
        raise ValueError(f"Reference escapes its source directory: {participant}")
    stem = relative.name[:-7] if relative.name.lower().endswith(".nii.gz") else relative.name[:-4]
    scan_id = "_".join((*relative.parts[:-2], stem))
    fs_root = (data_root / "freesurfer" / dataset / folder).resolve()
    mri = (fs_root / scan_id / "mri").resolve()
    if not mri.is_relative_to(fs_root):
        raise ValueError(f"FreeSurfer directory escapes its source: {participant}")
    return ScanRecord(
        dataset,
        split,
        participant,
        scan_id,
        raw_image,
        mri / "orig.mgz",
        mri / "aparc.DKTatlas+aseg.mgz",
        mri / "aseg.auto_noCCseg.mgz",
    )


def build_manifest(
    data_root: Path,
    exclusions_csv: Path,
    manifest_paths: dict[str, Path] | None = None,
) -> list[ScanRecord]:
    """Select only declared references and apply an exact, auditable exclusion list.

    Structural ambiguity is an error, not a reason to guess another scan or skip a row.
    Exclusions must contain dataset, split, participant, fs_scan and exclusion_reason.
    """
    data_root = Path(data_root).resolve()
    records = {}
    raw_paths = set()
    for dataset, path in manifest_sources(data_root, manifest_paths).items():
        for row in read_rows(path, {"participant", "split", "image"}):
            scan = reference_scan(data_root, dataset, row)
            key = dataset, scan.participant
            if key in records:
                raise ValueError(f"Duplicate or cross-split participant: {key}")
            if scan.raw_image in raw_paths:
                raise ValueError(f"Duplicate reference image path: {scan.raw_image}")
            records[key] = scan
            raw_paths.add(scan.raw_image)
    excluded = set()
    required = {"dataset", "split", "participant", "fs_scan", "exclusion_reason"}
    for row in read_rows(Path(exclusions_csv), required, allow_empty=True):
        key = row["dataset"].strip(), normalize_participant(row["participant"])
        scan = records.get(key)
        if key in excluded or scan is None:
            raise ValueError(f"Unknown or duplicate exclusion: {key}")
        if "include_in_analysis" in row and row["include_in_analysis"].strip().lower() != "false":
            raise ValueError(f"An exclusion row is marked for inclusion: {key}")
        if normalize_split(row["split"]) != scan.split or row["fs_scan"].strip() != scan.scan_id:
            raise ValueError(f"The exclusion does not match the selected reference: {key}")
        records[key] = replace(scan, exclusion_reason=row["exclusion_reason"].strip())
        excluded.add(key)
    return sorted(records.values(), key=lambda record: (record.dataset, record.split, record.participant))
