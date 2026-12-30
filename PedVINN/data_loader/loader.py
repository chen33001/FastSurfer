"""Build ordinary PyTorch loaders around lazy shards and the research sampler."""

import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from PedVINN.data_loader.dataset import PedVINNDataset
from PedVINN.data_loader.sampler import ParticipantBatchSampler


def _seed_worker(worker_id: int) -> None:
    """Seed worker-local libraries from PyTorch's private loader generator."""
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def get_dataloader(
    dataset: PedVINNDataset,
    batch_size: int,
    *,
    steps_per_epoch: int | None = None,
    seed: int | None = None,
    num_workers: int = 0,
    prefetch_factor: int = 2,
    pin_memory: bool = False,
) -> tuple[DataLoader, ParticipantBatchSampler | None]:
    """Return a training sampler or a complete, ordered validation loader.

    Spawn is used on both Windows and Linux. No inherited HDF5 handles or global
    training RNG are used; stochastic augmentation is outside this stage.
    """
    if type(batch_size) is not int or batch_size <= 0 or type(num_workers) is not int or num_workers < 0:
        raise ValueError("Batch size must be positive and worker count nonnegative")
    if type(prefetch_factor) is not int or prefetch_factor <= 0:
        raise ValueError("Prefetch factor must be positive")
    sampler = None
    if dataset.split == "training":
        sampler = ParticipantBatchSampler(dataset, batch_size, steps_per_epoch, seed)
    elif steps_per_epoch is not None or seed is not None:
        raise ValueError("Validation is exhaustive and does not accept a training draw schedule")
    options = {
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "worker_init_fn": _seed_worker,
        "generator": torch.Generator().manual_seed(seed if seed is not None else 0),
    }
    if num_workers:
        options.update(multiprocessing_context="spawn", prefetch_factor=prefetch_factor)
    if sampler is not None:
        return DataLoader(dataset, batch_sampler=sampler, **options), sampler
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False, **options), None
