# Lazy data loading and participant sampling

Use a successfully published [preprocessing output](PREPROCESSING.md) containing
`summary.json`, `preprocessed_manifest.csv`, and per-reference HDF5 files.
The preprocessing environment already contains all required dependencies for this stage.

`data_loader/dataset.py`, `sampler.py`, and `loader.py` follow the existing project's
data-layer organization and use ordinary PyTorch Dataset, Sampler, and DataLoader APIs.
No trainer, stochastic augmentation, validation metrics, or model-selection loop is
implemented here. Their integration remains a separate step.

## Read one plane and split

```python
from PedVINN.data_loader.dataset import PedVINNDataset
from PedVINN.data_loader.loader import get_dataloader

train = PedVINNDataset("/reports/preprocessing-run01", "axial", "training")
loader, sampler = get_dataloader(
    train,
    batch_size=4,
    steps_per_epoch=100,
    seed=123,
    num_workers=2,
    prefetch_factor=2,
)
```

The numbers above illustrate the API. Formal batch size, epoch length, and seed still
need to be fixed during training-pilot configuration; these examples do not freeze them.
Put multiprocessing entry points inside `if __name__ == "__main__":` in a script.

Initialization reads index/header and small slice/subject metadata, not image, label,
or weight arrays. Each item opens its shard in a context manager and reads one row.
No open HDF5 handles are retained or transferred to workers. All worker processes use
`spawn` on both Windows and Linux. No cohort-sized image array is held in the dataset.

The dataset checks successful publication, reference/plane counts, split and scan
identity, class ordering, geometry, aligned dataset lengths, and increasing slice
indices. Validation shards must retain every original slice. Held-out entries are
rejected. Input errors are fatal; a broken shard is never silently skipped.

Image padding and uint8-to-float normalization reuse upstream `ZeroPad2D` and `ToTensor`.
The original config's padded size is 320: images become float32 `(7,320,320)` in [0,1],
labels int64 `(320,320)`, and voxel weights float32 `(320,320)`. Padded voxel weights
are zero. `scale_factor` is `MODEL.BASE_RES / in_plane_spacing`, as upstream.
An explicit `padded_size` override is available for tests; oversize inputs are rejected.

Each item also returns dataset, participant, scan, split, plane, source slice index/axis,
un-padded `valid_shape`, source shape/affine, mapping fingerprint, and sampler occurrence.
Use `valid_shape` to remove padding and the recorded axes to reconstruct full volumes.
No extra axis reversal or resampling is introduced by the loader.

## Uniform participant sampling

For every draw, the training batch sampler selects a participant uniformly, then one
eligible slice from that participant's single selected scan uniformly. Sampling is
with replacement. Participants with more retained slices receive the same probability
as participants with fewer slices. Datasets are not balanced to equal probabilities.

Each epoch contains exactly `steps_per_epoch * batch_size` draws. The caller explicitly
sets both values. A private NumPy PCG64 generator derives each epoch's sequence from
the seed and epoch. DataLoader uses its own Torch generator, preserving the global
training RNG. Worker count and prefetch depth do not change the selected sample stream.

## Resume after completed work

DataLoader can request batches before the training process uses them. Iterating the
sampler therefore does **not** advance checkpointed progress. After a successful
optimization step, acknowledge that batch before saving a checkpoint:

```python
for batch in loader:
    # Forward, backward, optimizer.step(), and step-based scheduler work go here.
    sampler.commit_batch(batch)
    training_state.sampler_state = sampler.state_dict()
    # Save model/optimizer/scheduler/training_state together with save_resume().
```

`commit_batch` requires the next complete batch's epoch, step, and occurrence IDs;
duplicate or out-of-order acknowledgements fail. Keep one active training iterator.
Checkpoint only after completed-step boundaries, with the matching optimizer/model
state. There is no automatic commit when a batch is yielded.

When resuming, first restore the experiment checkpoint using the existing checkpoint
utility. Construct the same dataset/loader, then restore sampler state **before**
creating its iterator:

```python
sampler.load_state_dict(training_state.sampler_state)
for batch in loader:
    # Continue training, acknowledging each completed batch.
    ...
```

The sampler replays the epoch's private RNG prefix and yields from the first
uncommitted step. Prefetched batches and worker queues are discarded and regenerated.
State binds the seed, batch size, steps per epoch, NumPy version, and dataset/config
fingerprint. Mismatches fail; worker count may change. After committing the complete
epoch, call `sampler.next_epoch()` before creating the next iterator. Formal Trainer
integration must keep TrainingState epoch/global-step counters consistent too.

Current data transforms are deterministic. Random worker state and stochastic
augmentation are not checkpointed here. Any future augmentation must explicitly
preserve continuation using sample-occurrence identities or an equivalent tested design.

## Exhaustive validation

```python
validation = PedVINNDataset("/reports/preprocessing-run01", "axial", "validation")
validation_loader, _ = get_dataloader(validation, batch_size=8, num_workers=2)
```

Validation is sequential, keeps the final incomplete batch, and visits each retained
source slice exactly once. It accepts no training draw schedule. Source metadata is
preserved for the next step's complete-volume Dice aggregation; do not average
per-slice Dice scores as a substitute.

The dataset fingerprint excludes the current directory, so an intact output directory
can move to AWS without rewriting indexes. It fingerprints the published indexes and
selected shard metadata, not every HDF5 payload byte. Use trusted, immutable artifacts;
local file size/mtime changes after initialization are detected, and corrupt reads fail.
This is not a full-volume integrity or anatomical QC rerun. Linux/H100 execution and
real training throughput remain pending.
