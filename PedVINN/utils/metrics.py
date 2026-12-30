"""Exact voxel-count Dice with reference-defined structures and participant weighting."""

import math
from statistics import fmean

import numpy as np


def counts_for_labels(prediction, reference, num_classes: int) -> np.ndarray:
    """Return int64 reference-by-prediction counts, additive across volume slices."""
    prediction, reference = np.asarray(prediction), np.asarray(reference)
    if type(num_classes) is not int or num_classes < 2:
        raise ValueError("At least two classes are required")
    if prediction.shape != reference.shape or not reference.size:
        raise ValueError("Prediction/reference shapes must match and be nonempty")
    for values in (prediction, reference):
        if values.dtype.kind not in "biu" or values.min() < 0 or values.max() >= num_classes:
            raise ValueError("Labels must be integer indices inside the fixed class space")
    encoded = (
        reference.astype(np.int64, copy=False).ravel() * num_classes + prediction.astype(np.int64, copy=False).ravel()
    )
    return np.bincount(encoded, minlength=num_classes**2).reshape(num_classes, num_classes)


def summarize_counts(counts, class_ids, voxel_volume_mm3: float) -> dict:
    """Score a complete volume; omit reference-empty classes, retaining their FP volume."""
    counts, ids = np.asarray(counts), np.asarray(class_ids)
    if (
        ids.ndim != 1
        or len(ids) < 2
        or ids.dtype.kind not in "iu"
        or ids[0] != 0
        or np.any(ids < 0)
        or len(np.unique(ids)) != len(ids)
        or counts.shape != (len(ids), len(ids))
        or counts.dtype.kind not in "iu"
        or np.any(counts < 0)
    ):
        raise ValueError("Invalid confusion counts or class-ID ordering")
    if not math.isfinite(voxel_volume_mm3) or voxel_volume_mm3 <= 0:
        raise ValueError("Voxel volume must be finite and positive")
    references, predictions, intersections = counts.sum(axis=1), counts.sum(axis=0), counts.diagonal()
    structures, scores = [], []
    for index in range(1, len(ids)):
        present = bool(references[index] > 0)
        score = float(2 * intersections[index] / (references[index] + predictions[index])) if present else None
        if present:
            scores.append(score)
        structures.append(
            {
                "class_index": index,
                "label_id": int(ids[index]),
                "included": present,
                "dice": score,
                "reference_voxels": int(references[index]),
                "prediction_voxels": int(predictions[index]),
                "intersection_voxels": int(intersections[index]),
                "false_positive_mm3": None if present else float(predictions[index] * voxel_volume_mm3),
            }
        )
    if not scores:
        raise ValueError("No reference-present foreground structures; no valid selection score")
    return {"mean_dice": fmean(scores), "eligible_structures": len(scores), "structures": structures}


def _checked_score(value) -> float:
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Dice selection scores must be finite and in [0,1]")
    return value


def summarize_participants(participants: list[dict]) -> float:
    """Average participant means equally, independent of volume size or slice count."""
    if not participants:
        raise ValueError("No validation participants")
    keys = [(row["dataset"], row["participant"]) for row in participants]
    if len(set(keys)) != len(keys):
        raise ValueError("A participant contributes more than one validation reference")
    return fmean(_checked_score(row["mean_dice"]) for row in participants)


def is_improvement(candidate: float, best: float | None) -> bool:
    """Accept the first valid score, then strictly higher scores; ties keep the incumbent."""
    candidate = _checked_score(candidate)
    return best is None or candidate > _checked_score(best)
