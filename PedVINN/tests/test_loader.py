"""Lazy HDF5, participant sampling and prefetch-safe continuation contracts."""

import csv
import gc
import json
import shutil

import h5py
import numpy as np
import pytest
import torch

from PedVINN.data_loader.dataset import PedVINNDataset
from PedVINN.data_loader.loader import get_dataloader
from PedVINN.data_loader.sampler import ParticipantBatchSampler
from PedVINN.prepare_data import write_rows
from PedVINN.utils.checkpoint import TrainingState, load_resume, save_resume


def train_dataset(root):
    return PedVINNDataset(root, "axial", "training", padded_size=16)


def trace(batch):
    return list(
        zip(
            batch["sample_index"].tolist(),
            batch["sampler_epoch"].tolist(),
            batch["sampler_step"].tolist(),
            batch["draw_index"].tolist(),
            strict=True,
        )
    )


def test_initialization_reads_metadata_only_and_item_reuses_official_tensor_convention(shards, monkeypatch):
    original = h5py.Dataset.__getitem__
    reads = []

    def observed(dataset, key):
        if dataset.name in ("/orig_dataset", "/aseg_dataset", "/weight_dataset"):
            reads.append(key)
        return original(dataset, key)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", observed)
    dataset = train_dataset(shards)
    assert reads == []
    assert len(dataset) == 18
    item = dataset[0]
    assert len(reads) == 3 and all(isinstance(key, int) for key in reads)
    assert item["image"].shape == (7, 16, 16)
    assert item["image"].dtype == torch.float32
    assert item["image"][0, 0, 0].item() == pytest.approx(96 / 255)
    assert item["label"].dtype == torch.int64
    assert item["weight"].dtype == torch.float32
    assert torch.equal(item["scale_factor"], torch.ones(2))
    assert item["participant"] == "sub-003" and item["slice_index"] == 0
    assert item["source_axis"] == 1
    assert tuple(item["source_shape"].tolist()) == (16, 16, 16)


def test_default_padding_preserves_valid_region_and_zeroes_weight_outside(shards):
    item = PedVINNDataset(shards, "coronal", "training")[0]
    assert item["image"].shape == (7, 320, 320)
    assert tuple(item["valid_shape"].tolist()) == (16, 16)
    assert item["weight"][16:].count_nonzero() == 0
    assert item["image"][:, :, 16:].count_nonzero() == 0


def test_participants_are_uniform_despite_unequal_slice_counts(shards):
    dataset = train_dataset(shards)
    sampler = ParticipantBatchSampler(dataset, batch_size=4, steps_per_epoch=3000, seed=91)
    counts = {shard.participant: 0 for shard in dataset.shards}
    slices = {shard.participant: set() for shard in dataset.shards}
    for batch in sampler:
        for draw in batch:
            shard, local_index = dataset.locate(draw.index)
            counts[shard.participant] += 1
            slices[shard.participant].add(local_index)
    assert all(abs(value / 12000 - 1 / 3) < 0.025 for value in counts.values())
    assert sorted(len(indices) for indices in slices.values()) == [2, 5, 11]
    assert sampler.state_dict()["committed_steps"] == 0  # Iteration/prefetch alone never commits progress.


def test_validation_visits_every_source_slice_in_order_without_sampling(shards):
    dataset = PedVINNDataset(shards, "sagittal", "validation", padded_size=16)
    loader, sampler = get_dataloader(dataset, batch_size=3)
    indices = [index for batch in loader for index in batch["slice_index"].tolist()]
    assert sampler is None and indices == list(range(16))
    assert all(dataset[index]["sampler_step"] == -1 for index in (0, 15))


@pytest.mark.parametrize("workers", [0, 2])
def test_resume_uses_committed_batches_despite_prefetch(shards, workers):
    dataset = train_dataset(shards)
    loader, sampler = get_dataloader(
        dataset, batch_size=3, steps_per_epoch=6, seed=31, num_workers=workers, prefetch_factor=2
    )
    iterator = iter(loader)
    first = next(iterator)
    sampler.commit_batch(first)
    state = json.loads(json.dumps(sampler.state_dict()))
    assert state["committed_steps"] == 1
    expected = [trace(batch) for batch in iterator]
    del iterator, loader
    gc.collect()
    resumed_loader, resumed_sampler = get_dataloader(
        dataset, batch_size=3, steps_per_epoch=6, seed=31, num_workers=workers, prefetch_factor=2
    )
    resumed_sampler.load_state_dict(state)
    actual = []
    for batch in resumed_loader:
        actual.append(trace(batch))
        resumed_sampler.commit_batch(batch)
    assert actual == expected and len(actual) == 5
    assert len(resumed_sampler) == 0
    resumed_sampler.next_epoch()
    assert len(resumed_sampler) == 6 and resumed_sampler.epoch == 1
    assert list(resumed_sampler) != list(sampler)


def test_worker_count_does_not_change_draws_or_tensors(shards):
    dataset = train_dataset(shards)

    def collect(workers):
        loader, _ = get_dataloader(dataset, batch_size=2, steps_per_epoch=3, seed=87, num_workers=workers)
        return [(trace(batch), batch["image"].clone()) for batch in loader]

    serial, parallel = collect(0), collect(2)
    assert [part[0] for part in serial] == [part[0] for part in parallel]
    assert all(torch.equal(a[1], b[1]) for a, b in zip(serial, parallel, strict=True))


def test_sampler_is_bound_to_data_and_schedule_and_requires_ordered_acknowledgement(shards):
    dataset = train_dataset(shards)
    loader, sampler = get_dataloader(dataset, batch_size=2, steps_per_epoch=2, seed=7)
    batches = list(loader)
    with pytest.raises(ValueError):
        sampler.commit_batch(batches[1])
    with pytest.raises(ValueError):
        sampler.next_epoch()
    sampler.commit_batch(batches[0])
    with pytest.raises(ValueError):
        sampler.commit_batch(batches[0])
    for altered in (
        {"seed": 99},
        {"batch_size": 4},
        {"steps_per_epoch": 4},
        {"dataset_fingerprint": "wrong"},
        {"committed_steps": -1},
    ):
        with pytest.raises(ValueError):
            sampler.load_state_dict(sampler.state_dict() | altered)


def test_dataset_identity_survives_relocation_and_sampler_state_roundtrip(shards, tmp_path):
    dataset = train_dataset(shards)
    moved = tmp_path / "moved"
    shutil.copytree(shards, moved)
    relocated = train_dataset(moved)
    assert relocated.fingerprint == dataset.fingerprint
    first = ParticipantBatchSampler(dataset, 2, 3, 11)
    second = ParticipantBatchSampler(relocated, 2, 3, 11)
    second.load_state_dict(first.state_dict())
    assert list(first) == list(second)


def test_checkpoint_restores_sampler_for_the_same_next_batch(shards, tmp_path):
    dataset = train_dataset(shards)
    loader, sampler = get_dataloader(dataset, batch_size=2, steps_per_epoch=3, seed=5)
    iterator = iter(loader)
    sampler.commit_batch(next(iterator))
    state = TrainingState(global_step=1, sampler_state=sampler.state_dict())
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1)
    identity = {"run": "test", "dataset": dataset.fingerprint}
    path = tmp_path / "checkpoint.pt"
    save_resume(path, model, optimizer, scheduler, state, identity)
    restored = load_resume(path, model, optimizer, scheduler, identity)
    continuation, restored_sampler = get_dataloader(dataset, batch_size=2, steps_per_epoch=3, seed=5)
    restored_sampler.load_state_dict(restored.sampler_state)
    assert trace(next(iter(continuation))) == trace(next(iterator))


@pytest.mark.parametrize("kind", ["failed", "path", "duplicate", "held_out", "count", "incomplete", "indices", "shape"])
def test_rejects_unusable_shards_and_indexes(shards, kind):
    manifest = shards / "preprocessed_manifest.csv"
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    row = next(row for row in rows if row["split"] == "training" and row["plane"] == "axial")
    if kind == "failed":
        summary = json.loads((shards / "summary.json").read_text())
        summary["status"] = "failed"
        (shards / "summary.json").write_text(json.dumps(summary))
    elif kind == "path":
        row["h5_path"] = "../outside.h5"
    elif kind == "duplicate":
        rows.append(row.copy())
    elif kind == "held_out":
        row["split"] = "test"
    elif kind == "count":
        row["samples"] = str(int(row["samples"]) + 1)
    else:
        with h5py.File(shards / row["h5_path"], "r+") as handle:
            if kind == "incomplete":
                handle.attrs["complete"] = False
            elif kind == "indices":
                handle["slice_index"][1] = handle["slice_index"][0]
            else:
                del handle["weight_dataset"]
                handle.create_dataset("weight_dataset", data=np.ones((1, 16, 16)))
    write_rows(manifest, rows, list(rows[0]))
    with pytest.raises((ValueError, OSError)):
        train_dataset(shards)


def test_modified_shard_is_detected_before_reading_training_data(shards):
    dataset = train_dataset(shards)
    shard = dataset.shards[0]
    with h5py.File(shard.path, "r+") as handle:
        handle["aseg_dataset"][0, 0, 0] = 254
    with pytest.raises(ValueError, match="changed"):
        dataset[0]


def test_invalid_validation_coverage_and_target_payload_are_rejected(shards):
    validation_path = shards / "000003/sagittal.h5"
    with h5py.File(validation_path, "r+") as handle:
        handle["slice_index"][-1] = 14
    with pytest.raises(ValueError):
        PedVINNDataset(shards, "sagittal", "validation", padded_size=16)
    path = shards / "000002/axial.h5"
    with h5py.File(path, "r+") as handle:
        handle["aseg_dataset"][0, 0, 0] = 254
    dataset = train_dataset(shards)
    with pytest.raises(ValueError, match="target"):
        dataset[0]


def test_loading_does_not_consume_global_training_rng(shards):
    torch.manual_seed(23)
    np.random.seed(23)
    torch_state, numpy_state = torch.get_rng_state().clone(), np.random.get_state()
    loader, _ = get_dataloader(train_dataset(shards), batch_size=2, steps_per_epoch=2, seed=19)
    list(loader)
    assert torch.equal(torch.get_rng_state(), torch_state)
    assert np.array_equal(np.random.get_state()[1], numpy_state[1])
    assert np.random.get_state()[2:] == numpy_state[2:]


@pytest.mark.parametrize("kind", ["plane", "split", "pad", "epoch", "seed", "steps", "batch", "workers"])
def test_invalid_options_fail_early(shards, kind):
    with pytest.raises(ValueError):
        if kind == "plane":
            PedVINNDataset(shards, "other", "training")
        elif kind == "split":
            PedVINNDataset(shards, "axial", "test")
        elif kind == "pad":
            PedVINNDataset(shards, "axial", "training", padded_size=8)
        else:
            dataset = train_dataset(shards)
            options = {"batch_size": 2, "steps_per_epoch": 3, "seed": 1, "num_workers": 0}
            if kind == "epoch":
                ParticipantBatchSampler(dataset, 2, 3, 1, epoch=-1)
            else:
                options[
                    {"seed": "seed", "steps": "steps_per_epoch", "batch": "batch_size", "workers": "num_workers"}[kind]
                ] = -1
                get_dataloader(dataset, **options)
