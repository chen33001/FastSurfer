# AWS target and runtime checks

The base environment supports manifest preparation and synthetic VINN/checkpoint checks.
The additional preprocessing lock supports the official label utilities and HDF5 generation;
see [preprocessing instructions](../PREPROCESSING.md). The complete training environment
will add and lock its remaining dependencies when the training stage is implemented.

## Fixed target

`aws-target.json` records the selected AWS x86_64 DLAMI release dated **20261219**:
Ubuntu 26.04.1, PyTorch 2.14, NVIDIA driver 595.112.13, and support for P5 instances.
See the [AWS release notes](https://docs.aws.amazon.com/dlami/latest/devguide/aws-deep-learning-ami-gpupt214oss-ul2604-2026-12-21.html)
and [framework/CUDA table](https://docs.aws.amazon.com/dlami/latest/devguide/dlami-support-policy-table.html).
The project uses PyTorch 2.14.0 with the CUDA 13.0 wheel backend. This differs from
FastSurfer's default container CUDA 13.2 selection while retaining its required Torch version.

Python **3.14.3** is a separate project selection within FastSurfer's declared Python
3.14 build family; the linked AWS release does not establish the bundled Python patch version.
Use a separate environment rather than modifying `/opt/pytorch`.

AWS is not connected yet. Region, actual AMI ID, and H100 runtime validation remain
unset. Before launching an instance, query the exact dated image in your chosen region
and preserve its ID/name/creation date externally. Do not substitute a rolling `latest` image:

```bash
aws ec2 describe-images --region "$AWS_REGION" --owners amazon \
  --filters \
  'Name=name,Values=Deep Learning OSS Nvidia Driver AMI GPU PyTorch 2.14 (Ubuntu 26.04) 20261219' \
  'Name=architecture,Values=x86_64' 'Name=state,Values=available' \
  --query 'Images[].{ImageId:ImageId,Name:Name,CreationDate:CreationDate,OwnerId:OwnerId}' \
  --output json
```

Require exactly one result; record its region-specific ID in the external launch record.
If unavailable, review a replacement release separately. This command does not launch
or allocate any AWS resources.

## Install on the target Linux host

Use `uv 0.11.2` and run from the FastSurfer checkout root. The generated lock includes
transitive versions and artifact SHA-256 hashes, resolved for Linux x86_64/Python 3.14.

```bash
export PEDVINN_ENV="$HOME/venvs/pedvinn"
uv venv --python 3.14.3 "$PEDVINN_ENV"
uv pip sync --python "$PEDVINN_ENV/bin/python" --require-hashes \
  --torch-backend cu130 PedVINN/environment/requirements-linux-cu130.lock
```

The lock was resolved, but has not yet been installed or exercised on Linux/H100.
The NVIDIA driver comes from the selected AMI, not the Python lock. A separately
installed Python environment uses the CUDA libraries supplied by its Torch dependencies.
Do not install the root `requirements.txt` into this minimal environment: it represents
a larger pipeline with a different backend selection and may change the locked packages.

For development preprocessing, sync `requirements-preprocessing-linux-cu130.lock`
instead of `requirements-linux-cu130.lock`. It includes the base requirements plus
HDF5, Pandas, SciPy, scikit-image, and the process-memory monitor. It is also resolved
for the target platform, with Linux execution still pending.

## Verify the three planes

Keep data, official weights, baseline outputs, future fine-tuning outputs, and smoke
artifacts in separate external locations. The weight root must contain the three
unchanged `aparc_vinn_<plane>_v2.0.0.pkl` files. The verifier checks pinned SHA-256
values before loading the legacy files; the original published MD5 values are in
`FastSurferCNN/config/checkpoint_paths.yaml` and the source is
[Zenodo record 10390573](https://zenodo.org/records/10390573).

```bash
CUDA_VISIBLE_DEVICES=0 "$PEDVINN_ENV/bin/python" -m PedVINN.check_environment \
  --weights-root /weights/fastsurfer_vinn/v2.0.0 \
  --output-dir /reports/pedvinn-runtime-run01 \
  --device cuda:0 --size 256 --ami-id "$AMI_ID"
```

The CLI defaults to CUDA and fails if it is unavailable. For development on a CPU
environment with `torch==2.14.0+cpu`, explicitly use `--device cpu`. `--size 32` is an
optional reduced-geometry check; the default 256 preserves the original configuration.
The seven input channels, filters, classifier, and state-dict names stay unchanged.

Each plane strictly loads every model key, computes the original combined loss on
synthetic inputs, checks gradients and a parameter update, then saves and reloads a
new smoke checkpoint and compares outputs (rtol 1e-5, atol 1e-6). Fresh initialization
discards adult optimizer/scheduler/epoch/best-score state. The optimizer and scheduler
used here are disposable test settings, not the formal fine-tuning protocol.

Outputs include `summary.json`, observed `packages.txt`, and per-plane configs and
`smoke_training_state.pt`. They contain source revision/file hashes, weight checksums,
runtime versions, progress state, and timings. An existing output directory is refused.
Exit status is zero only when all three planes pass. Plane failures produce a failed
summary; invalid invocation or output paths can stop before report generation.
`h100_validated` becomes true only after all planes pass at size 256 on an observed H100;
it does not certify the AMI identity, dataset pipeline, training throughput, or accuracy.

These checks never read participant images or evaluate held-out predictions. Smoke
checkpoints must not be used as pretrained or formal experiment checkpoints.

## Experiment checkpoint contract

`utils/checkpoint.py` separates verified adult initialization from same-experiment
resume. A fresh `TrainingState` starts with epoch/step/bad-epoch counters at zero,
no best score, and empty sampler state. Construct new optimizer/scheduler instances
after initialization, as the smoke entry point does.

Resume restores model, optimizer, scheduler, progress, Python/NumPy/Torch/CUDA random
states, and caller-supplied sampler state. It requires an exact experiment-identity
match and matching optimizer/scheduler classes. The future training caller must bind
that identity to the run, plane, config, and data-manifest checksum, and restore sampler
position before creating workers or sampling. Worker queues and a production sampler
are not implemented in this stage. Numerical continuation across hardware is not guaranteed.
Resume files are trusted local artifacts: they contain serialized Python objects and
must not be loaded from untrusted sources. Existing checkpoints are never overwritten.
