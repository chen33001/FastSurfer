# PedVINN

Transfer learning for FastSurferVINN whole-brain segmentation of pediatric T1-weighted MRI, with downstream corpus callosum segmentation and morphometry evaluation using a fixed FastSurfer-CC pipeline.

Current stage: manifest preparation, traceable preprocessing, lazy data loading,
participant sampling, complete-volume plane validation, resumable fine-tuning,
and synthetic weight/runtime checks. AWS/H100 execution and inference fusion are pending.

## Verify the environment and pretrained weights

See [environment setup and runtime checks](environment/README.md) for the dated AWS
DLAMI target, Linux dependency lock, and three-plane forward/backward/checkpoint checks.
The command is `python -m PedVINN.check_environment`; weights and outputs stay external.
AWS/H100 execution remains pending until the actual environment is connected and verified.

## Prepare a manifest

Run from the FastSurfer checkout root using its Python environment with NumPy and NiBabel installed:

```bash
python -m PedVINN.prepare_data \
  --data-root /data/PedVINN \
  --exclusions /reports/excluded-scans.csv \
  --output-dir /reports/pedvinn-manifest-run01 \
  --expect training=409 validation=99 test=45
```

The data root contains `raw/` and `freesurfer/`. Default source manifests are
`raw/ds000228_split/participant_manifest.csv`,
`raw/ds003604-1.0.7_split/participant_manifest.csv`, and
`raw/calgary/selected_manifest.csv`. Required columns are `participant`, `split`, and `image`.
Calgary uses its explicit `copied_image` path when supplied, preserving its renamed local layout.
Historical path prefixes are rebased onto the data root; no scan is selected by directory traversal.
Only the preselected first reference is used, and later visits never replace excluded references.

Raw images follow `<source-folder>/<split>/sub-<id>/[session/]anat/<image>.nii[.gz]`.
FreeSurfer inputs follow `freesurfer/<dataset>/<split>/<scan-id>/mri/` and comprise
`orig.mgz`, `aparc.DKTatlas+aseg.mgz`, and `aseg.auto_noCCseg.mgz`.
The scan ID joins the participant, optional session directories, and image stem with underscores.
Dataset names are `ds000228`, `ds003604`, and `calgary`; Calgary's held-out directory is
`calgary_independent`, normalized to the manifest split `test`.

The fixed exclusion CSV requires `dataset`, `split`, `participant`, `fs_scan`, and
`exclusion_reason`. Each row must match its selected reference exactly. If present,
`include_in_analysis` must be `false`; a header-only CSV explicitly represents no exclusions.
Keep source manifests, exclusions, and generated participant reports outside Git.

The command checks required files, 3D headers, matching shapes and affines, integer label
types, and 1 mm conformed image spacing. It checks for byte-identical `orig.mgz` files by
default; `--skip-image-hash` disables this check. Byte hashes cannot identify differently
encoded duplicates or establish participant identity across datasets. These checks do not
replace anatomical review or full-volume voxel/integrity QC.

Use a new output directory outside both the repository and source data. Outputs are:

- `validation.csv`: every selected reference, including fixed exclusions and validation failures.
- `manifest.csv`: valid included references only, published when all checks and requested counts pass.
- `summary.json`: aggregate counts, errors, input paths, and source CSV SHA-256 hashes.

Exit status is zero on success and one on validation or input errors. Unexpected invalid
references are reported without silently excluding them. Structural input errors stop before
report generation. Existing output directories are never overwritten.
Counts are explicit assertions rather than hardcoded cohort selection rules.
For a subset of datasets, repeat `--manifest DATASET=/path/to/source.csv`; when supplied,
only those sources are used, and the exclusion list must contain only matching references.

The CLI remains thin; selection and validation live in `data_loader/`, following the existing
FastSurferCNN/HypVINN separation of responsibilities. It reuses FastSurfer's logging utility.
This stage does not generate HDF5 files or run model evaluation on the held-out set.

Run synthetic-data checks with `python -m pytest PedVINN/tests -o addopts=`.

## Preprocess development references

See [traceable preprocessing](PREPROCESSING.md) for the preprocessing environment,
explicit pilot selection, per-reference HDF5 format, and sample provenance.
Run `python -m PedVINN.generate_hdf5` only after manifest validation. Training slices
follow the original filtering convention; validation retains complete volumes.
Preprocessing does not implement model selection, statistics, or a training loop.

## Load slices and sample participants

See [data loading and sampling](DATA_LOADING.md) for the lazy HDF5 Dataset, participant-uniform
training batch sampler, explicit completed-batch acknowledgement for resume, and exhaustive
validation loader. The training runner integrates these components; stochastic
augmentation remains pending.

## Validate complete volumes and select a score

See [complete-volume validation](VALIDATION.md) for plane-specific, reference-present
foreground Dice, equal participant weighting, empty-reference false-positive volumes,
and strict best-score comparison. The validation runner checks every expected source
slice and excludes padding. The training runner uses this criterion for selection;
fused-evaluation integration remains pending.

## Fine-tune and resume

See [training and recovery](TRAINING.md) for the thin `run_model.py` entry point,
original model/loss/optimizer factories, explicit bounded pilot settings,
complete-validation selection and coherent checkpoint recovery. All datasets,
weights, checkpoints and per-participant reports remain outside Git.

## Research scope

- Compare the original adult-pretrained model with models fine-tuned on pediatric data.
- Evaluate whole-brain segmentation primarily through agreement with FreeSurfer-derived pseudo-reference labels.
- Evaluate anatomical accuracy separately if independent manual annotations become available. Agreement with pseudo-reference labels does not establish accuracy against manual annotations.
- Keep the FastSurfer-CC version and configuration fixed when evaluating downstream segmentation, morphometry, and processing failures.

## Version control and review

Use the existing FastSurfer repository. New commits for PedVINN work must contain changes only within `PedVINN/`.
The remote repository retains the complete FastSurfer files and history.

Use a separate branch and pull request for each modification step. Before opening a pull request, verify that both its commits and its complete diff are limited to `PedVINN/`.
Wait for explicit user approval of the pull request before starting the next modification step. Merging requires a separate explicit instruction from the user.

All documentation within `PedVINN/` must be written in English. Local documents that are not uploaded may be written in Traditional Chinese.

Local study summaries, pending decisions, and work steps are recorded in the parent directory's `.agent-work/` folder, which is ignored by FastSurfer's `.gitignore`.
Research data, participant information, model weights, and large outputs remain outside the repository.
