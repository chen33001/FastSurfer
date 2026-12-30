"""Complete-volume aggregation, reconstruction, and checkpoint-selection contracts."""

import csv
import json
import shutil

import h5py
import numpy as np
import pytest
import torch
from torch.utils.data import SequentialSampler

from FastSurferCNN.data_loader import data_utils as upstream
from FastSurferCNN.utils.metrics import dice_score
from PedVINN.data_loader.dataset import PedVINNDataset
from PedVINN.data_loader.loader import get_dataloader
from PedVINN.prepare_data import write_rows
from PedVINN.utils.metrics import counts_for_labels, is_improvement, summarize_counts, summarize_participants
from PedVINN.validation import VolumeAccumulator, reconstruct_volume, validate_plane, write_validation_report


def test_dice_uses_reference_present_foreground_and_reports_empty_reference_false_positives():
    reference = np.array([0, 1, 1, 2, 2, 0], dtype=np.uint8)
    prediction = np.array([3, 1, 0, 0, 0, 3], dtype=np.uint8)
    result = summarize_counts(counts_for_labels(prediction, reference, 4), [0, 11, 22, 33], 0.5)
    by_id = {row["label_id"]: row for row in result["structures"]}
    assert by_id[11]["dice"] == pytest.approx(2 / 3)
    assert by_id[22]["dice"] == 0
    assert by_id[33]["dice"] is None and not by_id[33]["included"]
    assert by_id[33]["false_positive_mm3"] == 1.0
    assert result["mean_dice"] == pytest.approx(1 / 3)
    assert result["eligible_structures"] == 2
    assert 0 not in by_id


def test_counts_match_original_binary_dice_and_sum_over_slices_before_scoring():
    reference = np.ones((2, 10), dtype=np.uint8)
    prediction = reference.copy()
    prediction[0] = 0
    reference[0, 1:] = 0
    matrix = sum(counts_for_labels(p, r, 2) for p, r in zip(prediction, reference, strict=True))
    score = summarize_counts(matrix, [0, 2], 1)["mean_dice"]
    assert score == pytest.approx(dice_score(prediction == 1, reference == 1))
    assert score == pytest.approx(20 / 21)
    assert score != pytest.approx(0.5)  # Mean slice Dice would be wrong.


def test_counts_accept_uint64_without_float_promotion():
    prediction = np.array([0, 1], dtype=np.uint64)
    assert np.array_equal(counts_for_labels(prediction, prediction, 2), np.eye(2, dtype=np.int64))


def test_participants_have_equal_weight_and_background_only_reference_is_invalid():
    rows = [
        {"dataset": "a", "participant": "sub-1", "mean_dice": 1.0},
        {"dataset": "b", "participant": "sub-2", "mean_dice": 0.0},
    ]
    assert summarize_participants(rows) == 0.5
    with pytest.raises(ValueError):
        summarize_participants(rows + [rows[0]])
    with pytest.raises(ValueError):
        summarize_counts(np.diag([100, 0, 0]), [0, 2, 4], 1)


@pytest.mark.parametrize(
    "candidate,best,wanted", [(0.0, None, True), (0.8, 0.7, True), (0.8, 0.8, False), (0.7, 0.8, False)]
)
def test_best_score_requires_strict_improvement(candidate, best, wanted):
    assert is_improvement(candidate, best) is wanted


@pytest.mark.parametrize("candidate,best", [(float("nan"), None), (0.8, 2.4), (1.1, None), (0.8, float("inf"))])
def test_invalid_scores_cannot_select_a_checkpoint(candidate, best):
    with pytest.raises(ValueError):
        is_improvement(candidate, best)


@pytest.mark.parametrize(
    "plane,transform",
    [
        ("axial", upstream.transform_axial),
        ("coronal", lambda values: values),
        ("sagittal", upstream.transform_sagittal),
    ],
)
def test_reconstruction_keeps_original_geometry_for_non_cubic_volumes(plane, transform):
    source = np.arange(6 * 8 * 10, dtype=np.int32).reshape(6, 8, 10)
    slices = np.transpose(transform(source), (2, 0, 1))
    indices = np.arange(len(slices))[::-1]
    actual = reconstruct_volume(slices[indices], indices, source.shape, plane)
    assert np.array_equal(actual, source)
    with pytest.raises(ValueError):
        reconstruct_volume(slices[:-1], indices[:-1], source.shape, plane)


def test_volume_accumulator_rejects_duplicate_missing_and_out_of_range_slices():
    accumulator = VolumeAccumulator((2, 3, 4), np.eye(4), "coronal", [0, 2])
    labels = np.ones((2, 3), dtype=np.uint8)
    accumulator.add(labels, labels, 0)
    with pytest.raises(ValueError):
        accumulator.add(labels, labels, 0)
    with pytest.raises(ValueError):
        accumulator.add(labels, labels, 4)
    with pytest.raises(ValueError):
        accumulator.finalize()
    for index in (3, 1, 2):
        accumulator.add(labels, labels, index)
    assert accumulator.finalize()["mean_dice"] == 1.0


class ConstantModel(torch.nn.Module):
    def __init__(self, classes, *, padding_only=False, invalid=False):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.tensor(0.0))
        self.dropout = torch.nn.Dropout()
        self.classes, self.padding_only, self.invalid = classes, padding_only, invalid

    def forward(self, image, scale_factor):
        logits = torch.zeros(len(image), self.classes, *image.shape[2:], device=image.device) + self.anchor * 0
        logits[:, 1] = 1
        if self.padding_only:
            logits[:, 2] = (image[:, 3] == 0) * 2
        if self.invalid:
            logits[:] = float("nan")
        return logits


@pytest.mark.parametrize("plane,classes", [("axial", 79), ("coronal", 79), ("sagittal", 51)])
def test_validation_reads_complete_volumes_crops_padding_and_restores_model_mode(shards, plane, classes):
    dataset = PedVINNDataset(shards, plane, "validation", padded_size=32)
    loader, _ = get_dataloader(dataset, 3)
    model = ConstantModel(classes, padding_only=True)
    model.train()
    model.dropout.eval()
    result = validate_plane(model, loader)
    assert result["status"] == "passed" and result["mean_dice"] == 1.0
    assert result["participant_count"] == 1 and result["seen_slices"] == 16
    assert result["class_ids"] == list(dataset.target_ids)
    assert result["plane"] == plane and result["dataset_fingerprint"] == dataset.fingerprint
    assert model.training and not model.dropout.training
    assert model.anchor.grad is None
    assert all(row["false_positive_mm3"] == 0 for row in result["participants"][0]["structures"] if not row["included"])


def test_validation_rejects_training_loader_and_nonfinite_predictions(shards):
    training = PedVINNDataset(shards, "axial", "training", padded_size=16)
    loader, _ = get_dataloader(training, 2, steps_per_epoch=1, seed=1)
    with pytest.raises(ValueError):
        validate_plane(ConstantModel(79), loader)
    validation = PedVINNDataset(shards, "axial", "validation", padded_size=16)
    loader, _ = get_dataloader(validation, 3)
    model = ConstantModel(79, invalid=True).train()
    with pytest.raises(ValueError, match="finite"):
        validate_plane(model, loader)
    assert model.training


def test_runner_weights_participants_equally_across_a_mixed_batch(shards):
    # Add a second complete validation reference with just one foreground voxel.
    shutil.copytree(shards / "000003", shards / "000004")
    for path in (shards / "000004").glob("*.h5"):
        with h5py.File(path, "r+") as handle:
            handle.attrs["participant"], handle.attrs["scan_id"] = "sub-005", "scan-4"
            handle["subject"][:] = ["sub-005"] * 16
            handle["scan_id"][:] = ["scan-4"] * 16
            handle["orig_dataset"][:] = 255
            handle["aseg_dataset"][:] = 0
            handle["aseg_dataset"][0, 0, 0] = 1
    index = shards / "preprocessed_manifest.csv"
    with index.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    rows += [
        row | {"participant": "sub-005", "scan_id": "scan-4", "h5_path": row["h5_path"].replace("000003", "000004")}
        for row in rows
        if row["split"] == "validation"
    ]
    write_rows(index, rows, list(rows[0]))
    summary = json.loads((shards / "summary.json").read_text())
    summary["records"].append(summary["records"][-1] | {"participant": "sub-005", "scan_id": "scan-4"})
    summary.update(
        selected_references=5, completed_references=5, total_samples=sum(int(row["samples"]) for row in rows)
    )
    (shards / "summary.json").write_text(json.dumps(summary))

    class OneGoodOneMissed(ConstantModel):
        def forward(self, image, scale_factor):
            logits = super().forward(image, scale_factor)
            missed = image[:, 3, 0, 0] > 0.7
            logits[missed] = 0
            logits[missed, 0] = 1
            return logits

    dataset = PedVINNDataset(shards, "axial", "validation", padded_size=16)
    loader, _ = get_dataloader(dataset, 3)  # Batch at the boundary contains both participants.
    report = validate_plane(OneGoodOneMissed(79), loader)
    assert report["participant_count"] == 2 and report["seen_slices"] == 32
    assert report["mean_dice"] == 0.5
    assert sorted(row["mean_dice"] for row in report["participants"]) == [0.0, 1.0]


def test_missing_or_repeated_validation_slices_cannot_produce_a_selection_score(shards):
    dataset = PedVINNDataset(shards, "axial", "validation", padded_size=16)
    loader, _ = get_dataloader(dataset, 3)
    batches = list(loader)

    class SuppliedBatches:
        sampler = SequentialSampler(dataset)

        def __init__(self, items):
            self.dataset, self.items = dataset, items

        def __iter__(self):
            return iter(self.items)

    with pytest.raises(ValueError):
        validate_plane(ConstantModel(79), SuppliedBatches(batches[:-1]))
    with pytest.raises(ValueError):
        validate_plane(ConstantModel(79), SuppliedBatches([batches[0], *batches]))


def test_reports_are_external_finite_and_refuse_failed_or_repeated_publication(shards, tmp_path):
    dataset = PedVINNDataset(shards, "axial", "validation", padded_size=16)
    loader, _ = get_dataloader(dataset, 4)
    report = validate_plane(ConstantModel(79), loader)
    output = tmp_path / "validation-report"
    write_validation_report(report, output)
    assert json.loads((output / "summary.json").read_text())["mean_dice"] == 1.0
    assert (output / "structures.csv").exists() and (output / "participants.csv").exists()
    with pytest.raises(FileExistsError):
        write_validation_report(report, output)
    with pytest.raises(ValueError):
        write_validation_report(report | {"status": "failed"}, tmp_path / "failed")
    with pytest.raises(ValueError):
        write_validation_report(report | {"participant_count": 2}, tmp_path / "inconsistent")


@pytest.mark.parametrize("kind", ["range", "shape", "dtype", "classes", "volume"])
def test_invalid_metric_inputs_fail(kind):
    with pytest.raises(ValueError):
        if kind == "range":
            counts_for_labels(np.array([3]), np.array([0]), 2)
        elif kind == "shape":
            counts_for_labels(np.zeros(2, dtype=int), np.zeros(3, dtype=int), 2)
        elif kind == "dtype":
            counts_for_labels(np.array([0.5]), np.array([0]), 2)
        elif kind == "classes":
            summarize_counts(np.eye(2, dtype=int), [0, 0], 1)
        else:
            summarize_counts(np.eye(2, dtype=int), [0, 2], 0)
