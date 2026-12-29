# Traceable development preprocessing

Run this stage after `prepare_data` has published a valid external `manifest.csv`.
It uses the manifest's explicit reference paths and preserves the fixed exclusions
and partitions. Only training and validation references are eligible. Held-out rows
are read as manifest metadata; their image files are never opened by this command.

Install the preprocessing dependency lock into a separate environment on the target
Linux host, following [environment setup](environment/README.md):

```bash
uv pip sync --python "$PEDVINN_ENV/bin/python" --require-hashes \
  --torch-backend cu130 PedVINN/environment/requirements-preprocessing-linux-cu130.lock
```

The lock is resolved for Linux x86_64/Python 3.14.3. Linux/H100 execution is pending;
the current runtime checks use Windows CPU. Preprocessing itself does not require a GPU.

## Start with an explicit pilot

Run from the repository root. Repeat `--subject DATASET:PARTICIPANT` to select a small
development subset. IDs below are placeholders, not a study participant list:

```bash
python -m PedVINN.generate_hdf5 \
  --manifest /reports/validated/manifest.csv \
  --output-dir /reports/preprocessing-pilot01 \
  --subject ds000228:sub-EXAMPLE01 \
  --subject ds003604:sub-EXAMPLE02
```

After reviewing pilot timing, storage, and RAM, explicitly use `--all-development`
instead of `--subject` to process every eligible development reference. The command
never implicitly starts a full run. Choose a new output directory outside the repository
and input-image folders. Existing output directories are refused. Input paths must be
absolute and valid on the current host; regenerate the source manifest after relocating
raw/FreeSurfer inputs to AWS. Completed HDF5 outputs use relative POSIX index paths
so the output directory can be copied intact to another host.

## Image, target, and slice conventions

- Read same-grid 1 mm LIA `orig.mgz` with uint8 intensities, DKT labels, and required
  `aseg.auto_noCCseg.mgz`. No resampling, implicit reorientation, or replacement scan selection occurs.
- Explicitly replace CC IDs 251-255, then call the upstream cortical cleanup/fusion
  and LUT mapping. Axial/coronal targets retain the original 79-class space; sagittal
  targets retain 51 classes. Missing classes in an individual image are allowed;
  each target index must remain inside its fixed classifier space.
- Reuse upstream transforms and seven-channel thick slices with edge replication.
  Intensities remain uint8 in HDF5; network normalization is a later loader responsibility.
- Training retains slices using the exact upstream rule `sum(mapped_label_indices) > 50`.
  This rule sums label indices, not foreground voxel counts. `--blank-threshold` changes
  the threshold explicitly and is recorded in the run summary. Validation retains every
  slice, including empty slices, for future complete-volume validation.
- Reuse median-frequency weighting capped at 5 plus the original edge weight of 5;
  optional high-resolution/cortex weighting is disabled. A temporary compact-ID copy
  is used only by the weight helper to handle missing classes safely. Actual targets
  are unchanged. Stored weights use float32.

## Output contract

Each reference has a numeric output folder containing axial, coronal, and sagittal
HDF5 files. Each file contains `orig_dataset` (N,H,W,7), `aseg_dataset` (N,H,W),
`weight_dataset` (N,H,W), `zoom_dataset` (N,2), and equally long `subject`, `scan_id`,
and `slice_index` datasets. Rows follow retained source slice order. `slice_index`
is the original index along the source axis: axial=1, coronal=2, sagittal=0.

File attributes retain dataset/split/participant/scan/plane, source affine, shape,
spacing, input checksums, target-ID ordering, mapping fingerprint, and completion state.
The fingerprint records the LUT and upstream/local implementation hashes. Files are
written in small batches and receive their `.h5` name only after successful completion;
incomplete `.partial` artifacts are diagnostic outputs.

On success, the directory also contains:

- `samples.csv`: one row per retained slice, including the HDF5 row, relative file path,
  source slice index, source axis, participant/scan/plane, and mapping fingerprint.
- `preprocessed_manifest.csv`: one row per completed reference/plane for a future loader.
- `summary.json`: accounting for every selected reference, source checksums, mapping
  identity, options, timing, HDF5 bytes, and sampled process RSS.

The RSS monitor samples host process memory every 20 ms, including interpreter/library
memory. It is an observed peak, not a guaranteed instantaneous maximum or GPU-memory
measurement. Pilot storage and memory do not establish the full cohort's requirements.

Failures return exit code one and remain visible in `summary.json`; processing attempts
the other selected references for complete accounting. Any failure or detected source
mutation prevents publication of both ready indexes. Successful partial work is retained
for diagnosis, with `diagnostic_samples.csv`, and must not be treated as a complete dataset.

This format intentionally uses per-reference files and explicit slice provenance rather
than the upstream cohort-wide size-grouped HDF5 layout. A compatible PedVINN loader and
participant sampler are the next separate implementation step; do not feed these files
directly into the original eager HDF5 loader.
