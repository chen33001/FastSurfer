"""Read published preprocessing shards one slice at a time, with source provenance."""

import hashlib
import json
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from FastSurferCNN.data_loader.augmentation import ToTensor, ZeroPad2D
from PedVINN.config.defaults import PLANES, load_config
from PedVINN.data_loader.data_utils import file_sha256
from PedVINN.data_loader.manifest import DATASETS, read_rows
from PedVINN.data_loader.sampler import SampleDraw

FORMAT = "PedVINN.preprocessing.v1"
AXES = {"axial": (2, 0, 1), "coronal": (0, 1, 2), "sagittal": (2, 1, 0)}


@dataclass(frozen=True)
class Shard:
    """Small immutable shard metadata; no image arrays or open HDF5 handles."""

    path: Path
    dataset: str
    participant: str
    scan_id: str
    samples: int
    source_axis: int
    source_shape: tuple
    affine: np.ndarray
    zooms: tuple
    indices: tuple
    source_hashes: dict
    signature: tuple


def _file_signature(path: Path) -> tuple:
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


def _published_rows(root: Path) -> tuple[list[dict], dict]:
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    if summary.get("format") != FORMAT or summary.get("status") != "passed" or summary.get("errors"):
        raise ValueError("A successful, published preprocessing run is required")
    required = {
        "dataset",
        "split",
        "participant",
        "scan_id",
        "plane",
        "h5_path",
        "samples",
        "source_axis",
        "mapping_fingerprint",
    }
    rows = read_rows(root / "preprocessed_manifest.csv", required)
    seen, paths, references = set(), set(), {}
    for row in rows:
        key = row["dataset"], row["participant"]
        if (
            row["dataset"] not in DATASETS
            or row["split"] not in ("training", "validation")
            or row["plane"] not in PLANES
        ):
            raise ValueError("Unknown or held-out entry in preprocessing index")
        identity = (*key, row["plane"])
        if identity in seen or int(row["samples"]) <= 0:
            raise ValueError("Duplicate or empty preprocessing shard")
        seen.add(identity)
        value = row["split"], row["scan_id"]
        if references.setdefault(key, value) != value:
            raise ValueError("A participant appears across splits or scans")
        relative = PurePosixPath(row["h5_path"])
        if relative.is_absolute() or ".." in relative.parts or "\\" in row["h5_path"] or ":" in row["h5_path"]:
            raise ValueError("Unsafe or nonportable HDF5 path")
        path = root.joinpath(*relative.parts).resolve()
        if not path.is_relative_to(root) or path.suffix != ".h5" or path in paths:
            raise ValueError("Escaping, duplicate or incomplete HDF5 path")
        paths.add(path)
        if row["mapping_fingerprint"] != summary["mapping"]["fingerprint"]:
            raise ValueError("Mixed label-mapping versions")
        if int(row["source_axis"]) != AXES[row["plane"]][2]:
            raise ValueError("Wrong source axis in preprocessing index")
    records = summary["records"]
    expected = {}
    for record in records:
        if record["status"] != "passed":
            raise ValueError("Incomplete reference in preprocessing summary")
        for plane in record["planes"]:
            key = record["dataset"], record["participant"], plane["plane"]
            if key in expected:
                raise ValueError("Duplicate summary reference")
            expected[key] = (record["split"], record["scan_id"], int(plane["samples"]))
    actual = {
        (row["dataset"], row["participant"], row["plane"]): (row["split"], row["scan_id"], int(row["samples"]))
        for row in rows
    }
    if (
        actual != expected
        or len(rows) != 3 * len(references)
        or len(records) != len(references)
        or summary["selected_references"] != len(records)
        or summary["completed_references"] != len(records)
        or summary["total_samples"] != sum(int(row["samples"]) for row in rows)
    ):
        raise ValueError("Preprocessing index does not reconcile with the run summary")
    return rows, summary


def _read_shard(root: Path, row: dict, target_ids: tuple, padded_size: int) -> Shard:
    path = root.joinpath(*PurePosixPath(row["h5_path"]).parts).resolve()
    signature = _file_signature(path)
    count = int(row["samples"])
    with h5py.File(path, "r") as handle:
        if handle.attrs.get("format") != FORMAT or not handle.attrs.get("complete", False):
            raise ValueError("Incomplete or unsupported HDF5 shard")
        for key in ("dataset", "split", "participant", "scan_id", "plane", "mapping_fingerprint"):
            if handle.attrs[key] != row[key]:
                raise ValueError(f"HDF5 provenance differs from its index: {key}")
        shape = tuple(int(value) for value in handle.attrs["source_shape"])
        affine = np.asarray(handle.attrs["source_affine"], dtype=np.float64)
        zooms = tuple(float(value) for value in handle.attrs["source_zooms"])
        axes = AXES[row["plane"]]
        if (
            len(shape) != 3
            or min(shape) <= 0
            or affine.shape != (4, 4)
            or not np.isfinite(affine).all()
            or len(zooms) != 3
            or not np.allclose(zooms, (1, 1, 1), atol=1e-4, rtol=1e-6)
            or int(handle.attrs["source_axis"]) != axes[2]
        ):
            raise ValueError("Invalid source geometry")
        height, width = shape[axes[0]], shape[axes[1]]
        if max(height, width) > padded_size:
            raise ValueError("Source slices exceed the configured padded size")
        for key, expected_shape, kind in (
            ("orig_dataset", (count, height, width, 7), "u"),
            ("aseg_dataset", (count, height, width), "u"),
            ("weight_dataset", (count, height, width), "f"),
            ("zoom_dataset", (count, 2), "f"),
            ("slice_index", (count,), "iu"),
            ("subject", (count,), "OS"),
            ("scan_id", (count,), "OS"),
        ):
            if handle[key].shape != expected_shape or handle[key].dtype.kind not in kind:
                raise ValueError(f"Misaligned shard dataset: {key}")
        if handle["orig_dataset"].dtype != np.uint8 or handle["aseg_dataset"].dtype != np.uint8:
            raise ValueError("Expected uint8 image/target arrays")
        indices = handle["slice_index"][:]
        if indices[0] < 0 or indices[-1] >= shape[axes[2]] or np.any(indices[1:] <= indices[:-1]):
            raise ValueError("Source slice indices are not strictly increasing and in range")
        if row["split"] == "validation" and not np.array_equal(indices, np.arange(shape[axes[2]])):
            raise ValueError("Validation must retain the complete source volume")
        for key, wanted in (("subject", row["participant"]), ("scan_id", row["scan_id"])):
            if not np.all(handle[key].asstr()[:] == wanted):
                raise ValueError("Per-slice subject/scan metadata is misaligned")
        if tuple(json.loads(handle.attrs["target_ids"])) != target_ids:
            raise ValueError("HDF5 target ordering differs from the original model LUT")
        hashes = json.loads(handle.attrs["source_hashes"])
        if set(hashes) != {"image_path", "label_path", "nocc_path"}:
            raise ValueError("Missing input-file provenance")
    if _file_signature(path) != signature:
        raise ValueError("HDF5 shard changed during initialization")
    return Shard(
        path,
        row["dataset"],
        row["participant"],
        row["scan_id"],
        count,
        axes[2],
        shape,
        affine,
        zooms,
        tuple(int(value) for value in indices),
        hashes,
        signature,
    )


class PedVINNDataset(Dataset):
    """Map-style dataset of one plane/split with bounded per-item HDF5 reads.

    Files open only inside context managers; no handles survive a call or cross
    worker boundaries. Published inputs must remain immutable for the run.
    """

    def __init__(self, root: Path, plane: str, split: str, *, padded_size: int | None = None):
        if plane not in PLANES or split not in ("training", "validation"):
            raise ValueError("Choose a known plane and a development split")
        cfg = load_config(plane)
        self.root, self.plane, self.split = Path(root).resolve(), plane, split
        self.padded_size = cfg.DATA.PADDED_SIZE if padded_size is None else padded_size
        if type(self.padded_size) is not int or self.padded_size <= 0:
            raise ValueError("Padded size must be a positive integer")
        self.base_res = cfg.MODEL.BASE_RES
        self.pad, self.to_tensor = ZeroPad2D(self.padded_size), ToTensor()
        try:
            rows, summary = _published_rows(self.root)
            # Import LUT helpers only in the constructing process, not spawned workers.
            from FastSurferCNN.data_loader.data_utils import get_labels_from_lut

            ids, sagittal_ids = get_labels_from_lut(
                str(Path(__file__).resolve().parents[2] / "FastSurferCNN/config/FastSurfer_ColorLUT.tsv")
            )
            self.target_ids = tuple(int(value) for value in (sagittal_ids if plane == "sagittal" else ids))
            reported_ids = summary["mapping"]["sagittal_labels" if plane == "sagittal" else "labels"]
            if tuple(reported_ids) != self.target_ids or len(self.target_ids) != cfg.MODEL.NUM_CLASSES:
                raise ValueError("Published target ordering is incompatible with the original model")
            selected = sorted(
                (row for row in rows if row["plane"] == plane and row["split"] == split),
                key=lambda row: (row["dataset"], row["participant"]),
            )
            if not selected:
                raise ValueError("No references for the requested plane/split")
            self.shards = tuple(_read_shard(self.root, row, self.target_ids, self.padded_size) for row in selected)
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Malformed preprocessing metadata: {exc}") from exc
        self.starts = tuple(np.cumsum([0] + [shard.samples for shard in self.shards]).tolist())
        identity = {
            "format": "PedVINN.dataset.v1",
            "plane": plane,
            "split": split,
            "padded_size": self.padded_size,
            "base_res": self.base_res,
            "target_ids": self.target_ids,
            "index_sha256": file_sha256(self.root / "preprocessed_manifest.csv"),
            "summary_sha256": file_sha256(self.root / "summary.json"),
            "shards": [
                {
                    "dataset": shard.dataset,
                    "participant": shard.participant,
                    "scan": shard.scan_id,
                    "indices": shard.indices,
                    "shape": shard.source_shape,
                    "affine": shard.affine.tolist(),
                    "source_hashes": shard.source_hashes,
                }
                for shard in self.shards
            ],
        }
        self.fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        self.mapping_fingerprint = summary["mapping"]["fingerprint"]

    def __len__(self) -> int:
        return self.starts[-1]

    def locate(self, index: int) -> tuple[Shard, int]:
        """Locate a global slice without storing an entry for every image array."""
        if not isinstance(index, (int, np.integer)) or isinstance(index, bool) or not 0 <= index < len(self):
            raise IndexError(index)
        number = bisect_right(self.starts, index) - 1
        return self.shards[number], int(index - self.starts[number])

    def __getitem__(self, key: int | SampleDraw) -> dict:
        index = key.index if isinstance(key, SampleDraw) else key
        shard, row = self.locate(index)
        if _file_signature(shard.path) != shard.signature:
            raise ValueError("Published HDF5 shard changed after dataset initialization")
        with h5py.File(shard.path, "r") as handle:
            image = handle["orig_dataset"][row]
            label = handle["aseg_dataset"][row]
            weight = handle["weight_dataset"][row].astype(np.float32)
            zooms = handle["zoom_dataset"][row]
        expected_zooms = np.asarray(shard.zooms)[list(AXES[self.plane][:2])]
        if not np.allclose(zooms, expected_zooms, atol=1e-4, rtol=1e-6):
            raise ValueError("Slice spacing differs from source geometry")
        if label.max() >= len(self.target_ids) or not np.isfinite(weight).all() or weight.min() < 0:
            raise ValueError("Invalid target index or voxel weight")
        valid_shape = label.shape
        converted = self.to_tensor(
            self.pad(
                {
                    "img": image,
                    "label": label,
                    "weight": weight,
                    "scale_factor": np.asarray(self.base_res / zooms, dtype=np.float32),
                }
            )
        )
        return {
            "image": converted["img"].contiguous(),
            "label": converted["label"].long(),
            "weight": converted["weight"].float(),
            "scale_factor": converted["scale_factor"],
            "dataset": shard.dataset,
            "participant": shard.participant,
            "scan_id": shard.scan_id,
            "plane": self.plane,
            "split": self.split,
            "sample_index": int(index),
            "row_index": row,
            "slice_index": shard.indices[row],
            "source_axis": shard.source_axis,
            "source_shape": torch.tensor(shard.source_shape),
            "source_affine": torch.tensor(shard.affine),
            "valid_shape": torch.tensor(valid_shape),
            "mapping_fingerprint": self.mapping_fingerprint,
            "sampler_epoch": key.epoch if isinstance(key, SampleDraw) else -1,
            "sampler_step": key.step if isinstance(key, SampleDraw) else -1,
            "draw_index": key.draw_index if isinstance(key, SampleDraw) else -1,
        }
