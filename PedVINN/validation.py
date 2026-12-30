"""Complete-volume, single-plane validation for participant-averaged checkpoint selection."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import SequentialSampler

from PedVINN.data_loader.dataset import AXES, PedVINNDataset
from PedVINN.prepare_data import write_rows
from PedVINN.utils.metrics import counts_for_labels, is_improvement, summarize_counts, summarize_participants

CRITERION = "PedVINN.plane_dice.v1"
ROOT = Path(__file__).resolve().parents[1]


def _geometry(source_shape, affine, plane):
    shape, affine = tuple(source_shape), np.asarray(affine, dtype=np.float64)
    if (
        plane not in AXES
        or len(shape) != 3
        or any(not isinstance(value, (int, np.integer)) or value <= 0 for value in shape)
        or affine.shape != (4, 4)
        or not np.isfinite(affine).all()
    ):
        raise ValueError("Invalid source geometry or plane")
    voxel_volume = float(abs(np.linalg.det(affine[:3, :3])))
    if not np.isfinite(voxel_volume) or voxel_volume <= 0:
        raise ValueError("Singular or invalid voxel geometry")
    axes = AXES[plane]
    return shape, affine, axes, voxel_volume


def reconstruct_volume(slices, indices, source_shape, plane: str) -> np.ndarray:
    """Restore all unpadded plane slices to the original source array orientation."""
    shape, _, axes, _ = _geometry(source_shape, np.eye(4), plane)
    slices, indices = np.asarray(slices), np.asarray(indices)
    expected = (shape[axes[2]], shape[axes[0]], shape[axes[1]])
    if (
        slices.shape != expected
        or indices.shape != (expected[0],)
        or indices.dtype.kind not in "iu"
        or not np.array_equal(np.sort(indices), np.arange(expected[0]))
    ):
        raise ValueError("Reconstruction requires each original source slice exactly once")
    ordered = np.empty_like(slices)
    ordered[indices] = slices
    plane_volume = ordered.transpose(1, 2, 0)
    return np.transpose(plane_volume, np.argsort(axes))


class VolumeAccumulator:
    """Track complete coverage and additive counts without storing full-volume logits."""

    def __init__(self, source_shape, affine, plane: str, class_ids):
        self.shape, self.affine, self.axes, self.voxel_volume = _geometry(source_shape, affine, plane)
        self.class_ids = tuple(class_ids)
        self.seen = np.zeros(self.shape[self.axes[2]], dtype=bool)
        self.counts = np.zeros((len(self.class_ids), len(self.class_ids)), dtype=np.int64)

    def add(self, prediction, reference, slice_index: int) -> None:
        if (
            not isinstance(slice_index, (int, np.integer))
            or isinstance(slice_index, bool)
            or not 0 <= slice_index < len(self.seen)
            or self.seen[slice_index]
        ):
            raise ValueError("Duplicate or invalid source slice index")
        expected_shape = self.shape[self.axes[0]], self.shape[self.axes[1]]
        if np.shape(prediction) != expected_shape or np.shape(reference) != expected_shape:
            raise ValueError("Unpadded slice shape differs from source geometry")
        self.counts += counts_for_labels(prediction, reference, len(self.class_ids))
        self.seen[slice_index] = True

    def finalize(self) -> dict:
        if not self.seen.all():
            raise ValueError(f"Incomplete validation volume: {int(self.seen.sum())}/{len(self.seen)} slices")
        return summarize_counts(self.counts, self.class_ids, self.voxel_volume) | {
            "seen_slices": len(self.seen),
            "source_shape": list(self.shape),
            "source_affine": self.affine.tolist(),
            "voxel_volume_mm3": self.voxel_volume,
        }


def validate_plane(model: torch.nn.Module, loader, device: str = "cpu") -> dict:
    """Evaluate every expected reference; any failure prevents a usable selection report.

    The caller places the model on device. Per-slice counts are equivalent to a
    single count over the reconstructed 3D volume. No missing participant or slice
    is silently excluded. Model modes are restored even if inference raises.
    """
    dataset = loader.dataset
    if not isinstance(dataset, PedVINNDataset) or dataset.split != "validation":
        raise ValueError("A validation PedVINNDataset is required")
    if not isinstance(loader.sampler, SequentialSampler):
        raise ValueError("Complete-volume validation requires the sequential loader")
    selected = torch.device(device)
    if selected.type not in ("cpu", "cuda") or (selected.type == "cuda" and not torch.cuda.is_available()):
        raise ValueError("Requested validation device is unavailable")
    if selected.type == "cuda" and selected.index is None:
        selected = torch.device("cuda", torch.cuda.current_device())
    if any(value.device != selected for value in (*model.parameters(), *model.buffers())):
        raise ValueError("Place the model on the requested validation device first")
    shards = {(shard.dataset, shard.participant, shard.scan_id): shard for shard in dataset.shards}
    volumes = {
        key: VolumeAccumulator(shard.source_shape, shard.affine, dataset.plane, dataset.target_ids)
        for key, shard in shards.items()
    }
    original_modes = [(module, module.training) for module in model.modules()]
    started = perf_counter()
    try:
        model.eval()
        with torch.inference_mode():
            for batch in loader:
                images = batch["image"].to(selected)
                logits = model(images, batch["scale_factor"].to(selected))
                expected_shape = (len(images), len(dataset.target_ids), *images.shape[2:])
                if not isinstance(logits, torch.Tensor) or tuple(logits.shape) != expected_shape:
                    raise ValueError("Model logits do not match the validation class/geometry contract")
                if not torch.isfinite(logits).all():
                    raise ValueError("Model predictions must be finite")
                predictions = logits.argmax(dim=1).cpu().numpy()
                references = batch["label"].detach().cpu().numpy()
                if references.shape != predictions.shape:
                    raise ValueError("Batch reference geometry differs from predictions")
                for index in range(len(images)):
                    key = batch["dataset"][index], batch["participant"][index], batch["scan_id"][index]
                    if (
                        key not in shards
                        or batch["plane"][index] != dataset.plane
                        or batch["split"][index] != "validation"
                    ):
                        raise ValueError("Unexpected validation reference, plane or split")
                    shard = shards[key]
                    shape = tuple(batch["source_shape"][index].tolist())
                    affine = batch["source_affine"][index].cpu().numpy()
                    if (
                        shape != shard.source_shape
                        or not np.array_equal(affine, shard.affine)
                        or int(batch["source_axis"][index]) != shard.source_axis
                        or batch["mapping_fingerprint"][index] != dataset.mapping_fingerprint
                    ):
                        raise ValueError("Batch source provenance differs from the frozen dataset")
                    height, width = (shape[axis] for axis in AXES[dataset.plane][:2])
                    if tuple(batch["valid_shape"][index].tolist()) != (height, width):
                        raise ValueError("Batch padding metadata differs from source geometry")
                    volumes[key].add(
                        predictions[index, :height, :width],
                        references[index, :height, :width],
                        int(batch["slice_index"][index]),
                    )
    finally:
        for module, was_training in original_modes:
            module.training = was_training
    participants = [
        {"dataset": key[0], "participant": key[1], "scan_id": key[2], "plane": dataset.plane, **volume.finalize()}
        for key, volume in volumes.items()
    ]
    return {
        "status": "passed",
        "criterion": CRITERION,
        "plane": dataset.plane,
        "dataset_fingerprint": dataset.fingerprint,
        "mapping_fingerprint": dataset.mapping_fingerprint,
        "class_ids": list(dataset.target_ids),
        "participant_count": len(participants),
        "seen_slices": sum(row["seen_slices"] for row in participants),
        "mean_dice": summarize_participants(participants),
        "participants": participants,
        "seconds": perf_counter() - started,
    }


def write_validation_report(report: dict, output_dir: Path) -> None:
    """Publish finite participant/structure reports outside Git, without overwriting."""
    output_dir = Path(output_dir).resolve()
    if output_dir.is_relative_to(ROOT):
        raise ValueError("Participant validation reports must be outside the repository")
    if report.get("status") != "passed" or report.get("criterion") != CRITERION:
        raise ValueError("Only a successfully completed validation can be published")
    is_improvement(report["mean_dice"], None)
    if (
        report["participant_count"] != len(report["participants"])
        or report["mean_dice"] != summarize_participants(report["participants"])
        or report["seen_slices"] != sum(row["seen_slices"] for row in report["participants"])
    ):
        raise ValueError("Validation report does not reconcile with participant results")
    encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
    participant_rows, structure_rows = [], []
    for row in report["participants"]:
        identity = {key: row[key] for key in ("dataset", "participant", "scan_id", "plane")}
        participant_rows.append(
            identity
            | {key: row[key] for key in ("mean_dice", "eligible_structures", "seen_slices", "voxel_volume_mm3")}
        )
        structure_rows.extend(identity | structure for structure in row["structures"])
    output_dir.mkdir(parents=True, exist_ok=False)
    write_rows(output_dir / "participants.csv", participant_rows, list(participant_rows[0]))
    write_rows(output_dir / "structures.csv", structure_rows, list(structure_rows[0]))
    (output_dir / "summary.json").write_text(encoded, encoding="utf-8")
