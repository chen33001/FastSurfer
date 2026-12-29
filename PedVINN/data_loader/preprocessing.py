"""Traceable per-reference preprocessing using the original FastSurfer label rules."""

import csv
import hashlib
import json
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

import h5py
import nibabel as nib
import numpy as np
import psutil

from FastSurferCNN.data_loader import data_utils as upstream
from FastSurferCNN.utils import logging
from PedVINN.config.defaults import PLANES
from PedVINN.data_loader.data_utils import file_sha256, validate_scan
from PedVINN.data_loader.manifest import DATASETS, ScanRecord, normalize_participant, normalize_split, read_rows
from PedVINN.prepare_data import write_rows

ROOT = Path(__file__).resolve().parents[2]
LUT_PATH = ROOT / "FastSurferCNN/config/FastSurfer_ColorLUT.tsv"
VERSION = "PedVINN.preprocessing.v1"
LOGGER = logging.get_logger(__name__)


@dataclass
class VolumePair:
    """Same-grid image and both official target spaces in source LIA orientation."""

    image: np.ndarray
    targets: np.ndarray
    sagittal_targets: np.ndarray
    affine: np.ndarray
    zooms: tuple
    source_hashes: dict
    cc_voxels: int


@dataclass
class PlaneSamples:
    """Volume views plus explicit retained indices; no cohort-sized slice copies."""

    plane: str
    images: np.ndarray
    labels: np.ndarray
    weights: np.ndarray
    indices: np.ndarray
    zooms: tuple
    source_axis: int


def mapping_identity() -> dict:
    """Fingerprint the LUT, upstream implementation, local adapter, and fixed rules."""
    lut = upstream.read_classes_from_lut(str(LUT_PATH))
    labels, sagittal = upstream.get_labels_from_lut(lut)
    if (len(labels), len(sagittal)) != (79, 51) or labels[0] != 0 or sagittal[0] != 0:
        raise ValueError("Unexpected official LUT class spaces")
    info = {
        "version": VERSION,
        "lut_path": str(LUT_PATH),
        "lut_sha256": file_sha256(LUT_PATH),
        "upstream_sha256": file_sha256(Path(upstream.__file__)),
        "adapter_sha256": file_sha256(Path(__file__)),
        "classes": {"axial": 79, "coronal": 79, "sagittal": 51},
        "labels": labels.tolist(),
        "sagittal_labels": sagittal.tolist(),
        "processing": "aparc",
        "noCCseg_required": True,
        "thickness": 3,
        "blank_rule": "sum(mapped_label_indices) > threshold; training only",
        "frequency_weight_cap": 5,
        "edge_weight": 5,
        "hires_weight": None,
    }
    info["fingerprint"] = hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()
    return info


def read_eligible_manifest(path: Path, subjects: list[str] | None = None) -> list[tuple[ScanRecord, str]]:
    """Read a validated manifest and select only explicit development references.

    Test rows are inspected as metadata only, never opened as images. A mixed
    validation/exclusion accounting CSV is not a valid training-manifest input.
    """
    required = {
        "dataset",
        "split",
        "participant",
        "scan_id",
        "raw_image",
        "image_path",
        "label_path",
        "nocc_path",
        "status",
    }
    records, seen, image_paths = [], set(), set()
    for row in read_rows(Path(path), required):
        dataset, participant = row["dataset"], normalize_participant(row["participant"])
        split = normalize_split(row["split"])
        key = f"{dataset}:{participant}"
        if dataset not in DATASETS or key in seen:
            raise ValueError(f"Unknown dataset or duplicate participant: {key}")
        if row["status"] != "valid" or row.get("exclusion_reason", "").strip() or row.get("issues", "").strip():
            raise ValueError(f"Manifest contains an ineligible reference: {key}")
        paths = [Path(row[name]) for name in ("raw_image", "image_path", "label_path", "nocc_path")]
        if not all(item.is_absolute() for item in paths):
            raise ValueError("Rebuild the manifest on this host; source paths must be absolute")
        paths = [item.resolve() for item in paths]
        if paths[1].resolve() in image_paths:
            raise ValueError(f"Duplicate reference image path: {key}")
        seen.add(key)
        image_paths.add(paths[1].resolve())
        if split in ("training", "validation"):
            scan = ScanRecord(dataset, split, participant, row["scan_id"], *paths)
            records.append((scan, row.get("image_sha256", "")))
    if subjects is not None:
        wanted = set(subjects)
        available = {f"{scan.dataset}:{scan.participant}" for scan, _ in records}
        if not wanted or len(wanted) != len(subjects) or not wanted.issubset(available):
            raise ValueError("Subject selection contains duplicates, unknown or held-out references")
        records = [(scan, digest) for scan, digest in records if f"{scan.dataset}:{scan.participant}" in wanted]
    if not records:
        raise ValueError("No development references selected")
    return sorted(records, key=lambda pair: (pair[0].dataset, pair[0].split, pair[0].participant))


def source_hashes(scan: ScanRecord) -> dict:
    """Record all three compressed input files; raw acquisition images are not loaded."""
    return {name: file_sha256(getattr(scan, name)) for name in ("image_path", "label_path", "nocc_path")}


def load_pair(scan: ScanRecord, expected_image_hash: str = "") -> VolumePair:
    """Validate and map unmodified FS references, explicitly replacing labels 251-255."""
    if scan.split not in ("training", "validation") or scan.exclusion_reason:
        raise ValueError("Only included development references can be preprocessed")
    checked = validate_scan(scan, hash_images=False)
    if checked.status != "valid":
        raise ValueError("; ".join(checked.issues))
    hashes = source_hashes(scan)
    if expected_image_hash and hashes["image_path"] != expected_image_hash:
        raise ValueError("Image checksum differs from the validated manifest")
    image_file = nib.load(scan.image_path)
    if nib.aff2axcodes(image_file.affine) != ("L", "I", "A"):
        raise ValueError("Expected the original conformed LIA orientation; no implicit reorientation")
    image = np.asanyarray(image_file.dataobj)
    if image.dtype != np.uint8 or not image.any():
        raise ValueError("Expected a nonempty uint8 conformed intensity image")
    labels = np.asanyarray(nib.load(scan.label_path).dataobj)
    nocc = np.asanyarray(nib.load(scan.nocc_path).dataobj)
    if any(values.min() < 0 or values.max() > 32767 for values in (labels, nocc)):
        raise ValueError("Reference labels are outside the supported FreeSurfer ID range")
    if np.any((nocc >= 251) & (nocc <= 255)):
        raise ValueError("noCCseg still contains corpus-callosum IDs 251-255")
    cc_voxels = int(np.count_nonzero((labels >= 251) & (labels <= 255)))
    lut = upstream.read_classes_from_lut(str(LUT_PATH))
    full_ids, sagittal_ids = upstream.get_labels_from_lut(lut)
    targets, sagittal = upstream.map_aparc_aseg2label(
        labels.astype(np.int32, copy=True),
        full_ids,
        sagittal_ids,
        upstream.unify_lateralized_labels(lut),
        aseg_nocc=nocc,
        processing="aparc",
    )
    for values, count in ((targets, 79), (sagittal, 51)):
        if values.min() < 0 or values.max() >= count:
            raise ValueError("Mapped targets are outside the original classifier space")
    return VolumePair(
        image,
        targets.astype(np.uint8),
        sagittal.astype(np.uint8),
        image_file.affine,
        tuple(float(value) for value in image_file.header.get_zooms()),
        hashes,
        cc_voxels,
    )


def sample_weights(targets: np.ndarray) -> np.ndarray:
    """Reuse upstream frequency/edge weighting when a volume lacks some target IDs.

    The upstream helper indexes present-class frequencies by class ID. Compact a
    temporary weight-only copy to avoid sparse-ID indexing errors. Counts and the
    zero/nonzero finite-difference edge mask are preserved; training targets stay
    unchanged. High-resolution/cortex weighting is disabled, as in CLI defaults.
    """
    present = np.unique(targets)
    lookup = np.zeros(256, dtype=np.uint8)
    lookup[present] = np.arange(len(present), dtype=np.uint8)
    return upstream.create_weight_mask(
        lookup[targets], max_weight=5, max_edge_weight=5, max_hires_weight=None, cortex_mask=False, gradient=True
    ).astype(np.float32)


def make_plane(volume: VolumePair, plane: str, split: str, blank_threshold: int = 50) -> PlaneSamples:
    """Keep original seven-channel edge padding and explicit source slice positions."""
    if plane not in PLANES or split not in ("training", "validation") or blank_threshold < 0:
        raise ValueError("Invalid development plane, split or blank threshold")
    target = volume.sagittal_targets if plane == "sagittal" else volume.targets
    weights = sample_weights(target)
    transform = {
        "axial": upstream.transform_axial,
        "sagittal": upstream.transform_sagittal,
        "coronal": lambda values: values,
    }[plane]
    image, target, weights = [transform(values) for values in (volume.image, target, weights)]
    axes = {"axial": (2, 0, 1), "sagittal": (2, 1, 0), "coronal": (0, 1, 2)}[plane]
    indices = np.arange(target.shape[2])
    if split == "training":
        indices = indices[np.sum(target, axis=(0, 1)) > blank_threshold]
    if not len(indices):
        raise ValueError("No eligible training slices remain")
    return PlaneSamples(
        plane,
        np.transpose(upstream.get_thick_slices(image, 3), (2, 0, 1, 3)),
        np.transpose(target, (2, 0, 1)),
        np.transpose(weights, (2, 0, 1)),
        indices,
        tuple(volume.zooms[index] for index in axes[:2]),
        axes[2],
    )


def write_plane(path: Path, samples: PlaneSamples, scan: ScanRecord, volume: VolumePair, mapping: dict) -> dict:
    """Stream bounded slice batches into a new per-reference/per-plane HDF5 file."""
    path = Path(path)
    partial = path.with_suffix(path.suffix + ".partial")
    if path.exists() or partial.exists():
        raise FileExistsError(path)
    count = len(samples.indices)
    height, width = samples.labels.shape[1:]
    with h5py.File(partial, "x") as handle:
        handle.attrs.update(
            format=VERSION,
            complete=False,
            dataset=scan.dataset,
            split=scan.split,
            participant=scan.participant,
            scan_id=scan.scan_id,
            plane=samples.plane,
            source_axis=samples.source_axis,
            source_affine=volume.affine,
            source_shape=volume.image.shape,
            source_zooms=volume.zooms,
            mapping_fingerprint=mapping["fingerprint"],
            source_hashes=json.dumps(volume.source_hashes),
            target_ids=json.dumps(mapping["sagittal_labels"] if samples.plane == "sagittal" else mapping["labels"]),
        )
        for key, shape, dtype in (
            ("orig_dataset", (count, height, width, 7), "u1"),
            ("aseg_dataset", (count, height, width), "u1"),
            ("weight_dataset", (count, height, width), "f4"),
        ):
            handle.create_dataset(key, shape=shape, dtype=dtype, chunks=(1, *shape[1:]), compression="lzf")
        handle.create_dataset("slice_index", data=samples.indices)
        handle.create_dataset("zoom_dataset", data=np.tile(samples.zooms, (count, 1)))
        text = h5py.string_dtype(encoding="utf-8")
        for key, value in (("subject", scan.participant), ("scan_id", scan.scan_id)):
            handle.create_dataset(key, data=np.asarray([value] * count, dtype=object), dtype=text)
        for start in range(0, count, 8):
            stop = min(start + 8, count)
            indices = samples.indices[start:stop]
            handle["orig_dataset"][start:stop] = samples.images[indices]
            handle["aseg_dataset"][start:stop] = samples.labels[indices]
            handle["weight_dataset"][start:stop] = samples.weights[indices]
        handle.attrs["complete"] = True
    partial.rename(path)
    return {
        "plane": samples.plane,
        "samples": count,
        "file": str(path),
        "bytes": path.stat().st_size,
        "source_axis": samples.source_axis,
        "source_slices": len(samples.labels),
        "array_bytes": volume.image.nbytes
        + volume.targets.nbytes
        + volume.sagittal_targets.nbytes
        + samples.weights.nbytes,
    }


@contextmanager
def memory_monitor():
    """Sample process RSS every 20 ms; this is observed host RAM, not GPU memory."""
    process = psutil.Process()
    initial = process.memory_info().rss
    stats = {"initial_rss_bytes": initial, "peak_rss_bytes": initial, "rss_sampling_seconds": 0.02}
    stop = Event()

    def poll():
        while not stop.wait(0.02):
            stats["peak_rss_bytes"] = max(stats["peak_rss_bytes"], process.memory_info().rss)

    watcher = Thread(target=poll, daemon=True)
    watcher.start()
    try:
        yield stats
    finally:
        stop.set()
        watcher.join()
        stats["peak_rss_bytes"] = max(stats["peak_rss_bytes"], process.memory_info().rss)


def run_preprocessing(
    manifest: Path, output_dir: Path, subjects: list[str] | None = None, blank_threshold: int = 50
) -> dict:
    """Account for every selected reference; publish ready indexes only on success."""
    manifest, output_dir = Path(manifest).resolve(), Path(output_dir).resolve()
    if output_dir.is_relative_to(ROOT):
        raise ValueError("Preprocessing outputs must be outside the repository")
    if output_dir.exists():
        raise FileExistsError(output_dir)
    if blank_threshold < 0:
        raise ValueError("Blank threshold must be nonnegative")
    manifest_hash = file_sha256(manifest)
    selected = read_eligible_manifest(manifest, subjects)
    if manifest.is_relative_to(output_dir):
        raise ValueError("Output directory must not contain the source manifest")
    for scan, _ in selected:
        for source in (scan.raw_image, scan.image_path, scan.label_path, scan.nocc_path):
            if output_dir.is_relative_to(source.parent) or source.is_relative_to(output_dir):
                raise ValueError("Output directory must be separate from source files")
    mapping = mapping_identity()
    output_dir.mkdir(parents=True)
    started = perf_counter()
    report = {
        "format": VERSION,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "status": "running",
        "manifest": str(manifest),
        "manifest_sha256": manifest_hash,
        "mapping": mapping,
        "blank_threshold": blank_threshold,
        "selected_references": len(selected),
        "completed_references": 0,
        "records": [],
        "total_samples": 0,
        "hdf5_bytes": 0,
        "errors": [],
    }
    fields = [
        "dataset",
        "split",
        "participant",
        "scan_id",
        "plane",
        "h5_path",
        "row_index",
        "slice_index",
        "source_axis",
        "mapping_fingerprint",
    ]
    ready_rows = []
    partial_index = output_dir / "samples.partial.csv"
    with memory_monitor() as memory, partial_index.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for number, (scan, expected_hash) in enumerate(selected):
            record = {
                "dataset": scan.dataset,
                "split": scan.split,
                "participant": scan.participant,
                "scan_id": scan.scan_id,
                "status": "running",
                "planes": [],
            }
            case_started = perf_counter()
            LOGGER.info("Preprocessing reference %s/%s (%s, %s)", number + 1, len(selected), scan.dataset, scan.split)
            volume = samples = None
            try:
                volume = load_pair(scan, expected_hash)
                folder = output_dir / f"{number:06d}"
                folder.mkdir()
                for plane in PLANES:
                    samples = make_plane(volume, plane, scan.split, blank_threshold)
                    entry = write_plane(folder / f"{plane}.h5", samples, scan, volume, mapping)
                    record["planes"].append(entry)
                    base = {
                        "dataset": scan.dataset,
                        "split": scan.split,
                        "participant": scan.participant,
                        "scan_id": scan.scan_id,
                        "plane": plane,
                        "h5_path": Path(entry["file"]).relative_to(output_dir).as_posix(),
                        "source_axis": samples.source_axis,
                        "mapping_fingerprint": mapping["fingerprint"],
                    }
                    writer.writerows(
                        {**base, "row_index": index, "slice_index": int(source_index)}
                        for index, source_index in enumerate(samples.indices)
                    )
                    ready_rows.append({**base, "samples": entry["samples"]})
                    report["total_samples"] += entry["samples"]
                    report["hdf5_bytes"] += entry["bytes"]
                if source_hashes(scan) != volume.source_hashes:
                    raise ValueError("Source files changed during preprocessing")
                record.update(status="passed", source_hashes=volume.source_hashes, cc_voxels=volume.cc_voxels)
                report["completed_references"] += 1
            except (OSError, ValueError, AssertionError, IndexError, RuntimeError, EOFError) as exc:
                record.update(status="failed", error=str(exc))
                report["errors"].append(f"Reference {number} failed: {exc}")
                LOGGER.error("Reference %s failed: %s", number, exc)
            finally:
                # Release even partially prepared volumes before reading another reference.
                del volume, samples
            record["seconds"] = perf_counter() - case_started
            report["records"].append(record)
    report.update(memory)
    report["seconds"] = perf_counter() - started
    if file_sha256(manifest) != manifest_hash or mapping_identity()["fingerprint"] != mapping["fingerprint"]:
        report["errors"].append("Manifest or label-mapping sources changed during preprocessing")
    report["status"] = "failed" if report["errors"] else "passed"
    if not report["errors"]:
        partial_index.rename(output_dir / "samples.csv")
        write_rows(output_dir / "preprocessed_manifest.csv", ready_rows, list(ready_rows[0]))
    else:
        partial_index.rename(output_dir / "diagnostic_samples.csv")
    (output_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
