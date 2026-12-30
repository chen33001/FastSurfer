"""Participant-uniform batch draws with explicitly committed progress for resume."""

from typing import NamedTuple

import numpy as np
import torch
from torch.utils.data import Sampler


class SampleDraw(NamedTuple):
    """A selected slice and its deterministic occurrence in an epoch."""

    index: int
    epoch: int
    step: int
    draw_index: int


class ParticipantBatchSampler(Sampler):
    """Choose participants uniformly, then slices uniformly, with replacement.

    Iteration may run ahead under DataLoader prefetching. Only commit_batch advances
    checkpointed progress, and the caller must invoke it after completing a batch.
    A fresh private epoch RNG replays the deterministic prefix when resuming; no
    prefetched queue or cohort-sized draw schedule is saved.
    """

    def __init__(self, dataset, batch_size: int, steps_per_epoch: int, seed: int, epoch: int = 0):
        if dataset.split != "training":
            raise ValueError("Participant sampling is only for training")
        for value in (batch_size, steps_per_epoch):
            if type(value) is not int or value <= 0:
                raise ValueError("Batch size and steps per epoch must be positive integers")
        if type(seed) is not int or not 0 <= seed < 2**63 or type(epoch) is not int or epoch < 0:
            raise ValueError("Seed and epoch must be nonnegative integers; seed must fit int64")
        self.dataset = dataset
        self.batch_size, self.steps_per_epoch, self.seed = batch_size, steps_per_epoch, seed
        self.epoch, self.committed_steps = epoch, 0

    def __len__(self) -> int:
        return self.steps_per_epoch - self.committed_steps

    def __iter__(self):
        epoch, start = self.epoch, self.committed_steps
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([self.seed, epoch])))
        for step in range(self.steps_per_epoch):
            participants = rng.integers(len(self.dataset.shards), size=self.batch_size)
            batch = []
            for position, participant in enumerate(participants):
                row = int(rng.integers(self.dataset.shards[participant].samples))
                batch.append(
                    SampleDraw(self.dataset.starts[participant] + row, epoch, step, step * self.batch_size + position)
                )
            if step >= start:
                yield batch

    def commit_batch(self, batch: dict) -> None:
        """Acknowledge exactly the next completed batch, never prefetched batches."""
        epoch, step, draws = [
            torch.as_tensor(batch[key]).reshape(-1).cpu() for key in ("sampler_epoch", "sampler_step", "draw_index")
        ]
        wanted = torch.arange(self.committed_steps * self.batch_size, (self.committed_steps + 1) * self.batch_size)
        if (
            self.committed_steps >= self.steps_per_epoch
            or len(epoch) != self.batch_size
            or len(step) != self.batch_size
            or not torch.all(epoch == self.epoch)
            or not torch.all(step == self.committed_steps)
            or not torch.equal(draws, wanted)
        ):
            raise ValueError("Commit must acknowledge the next complete batch in this epoch")
        self.committed_steps += 1

    def state_dict(self) -> dict:
        """Return JSON-compatible schedule identity and completed position."""
        return {
            "format": "PedVINN.participant_sampler.v1",
            "dataset_fingerprint": self.dataset.fingerprint,
            "batch_size": self.batch_size,
            "steps_per_epoch": self.steps_per_epoch,
            "seed": self.seed,
            "numpy_version": np.__version__,
            "epoch": self.epoch,
            "committed_steps": self.committed_steps,
        }

    def load_state_dict(self, state: dict) -> None:
        """Require the same frozen data and schedule; worker count may change."""
        expected = self.state_dict()
        required = set(expected)
        if set(state) != required or any(
            state[key] != expected[key] for key in required - {"epoch", "committed_steps"}
        ):
            raise ValueError("Sampler state is incompatible with this dataset or schedule")
        epoch, position = state["epoch"], state["committed_steps"]
        if (
            type(epoch) is not int
            or epoch < 0
            or type(position) is not int
            or not 0 <= position <= self.steps_per_epoch
        ):
            raise ValueError("Invalid sampler epoch or completed position")
        self.epoch, self.committed_steps = epoch, position

    def next_epoch(self) -> None:
        """Start the next deterministic epoch only after all batches are committed."""
        if self.committed_steps != self.steps_per_epoch:
            raise ValueError("Finish and commit the current epoch before advancing")
        self.epoch += 1
        self.committed_steps = 0
