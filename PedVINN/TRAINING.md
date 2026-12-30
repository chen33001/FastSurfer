# Fine-tuning and resumable pilot runs

Run one plane at a time from the repository root with `python -m PedVINN.run_model`.
The module follows the upstream `run_model.py` / `train.py` separation and reuses
FastSurferCNN's model, optimizer, scheduler and combined Dice/cross-entropy loss
factories. It keeps the original VINN channels, filters and plane label counts.
All layers remain trainable. This stage uses the existing deterministic slice
transforms; stochastic augmentation is not implemented.

Use the environment in [environment setup](environment/README.md). Prepared inputs
must pass [preprocessing](PREPROCESSING.md) publication checks and contain both
training and validation references. The runner never loads the held-out split.
The three official pretrained files remain in an external weights directory.
Their pinned SHA-256 values are checked before loading. Adult optimizer state,
epoch and best score are discarded for a fresh run.

## Explicit pilot settings

The following is a bounded software pilot example, not the final experiment
protocol or an H100 throughput estimate. Replace paths with external directories.
Choose batch sizes, steps, epochs, seed, learning rate, optimizer, scheduler,
patience and step/time budgets explicitly. These controls can also come from a
YACS YAML file supplied with `--cfg`; command-line settings override it.

```bash
python -m PedVINN.run_model \
  --plane axial \
  --data-root /data/pedvinn-preprocessed \
  --weights-root /weights/fastsurfer_vinn/v2.0.0 \
  --output-dir /experiments/pedvinn/axial-pilot-01 \
  --run-id axial-pilot-01 \
  --device cuda:0 --workers 0 \
  --batch-size 1 --val-batch-size 2 \
  --epochs 2 --steps-per-epoch 2 \
  --lr 0.0001 --optimizer adamW --scheduler NoScheduler \
  --seed 19 --patience 0 \
  --max-steps 4 --max-seconds 600 \
  --validate-every 1 --checkpoint-steps 1
```

Missing required scientific controls cause an error rather than inheriting the
adult training epochs or learning rate. `--patience 0` disables early stopping.
The original configuration supplies remaining optimizer coefficients; the full
resolved configuration is saved in `config.yaml`. Use YAML to change these
coefficients or scheduler parameters. Architecture/geometry changes are rejected.
`--smoke-size 32` is reserved for small synthetic integration inputs and changes
only spatial geometry. Omit it for study data and the original model geometry.

An epoch contains the explicitly requested number of participant-uniform sampled
training batches, not a sequential traversal of every slice. Validation visits
every source slice exactly once and uses the [complete-volume score](VALIDATION.md).
No loss average or per-slice Dice is used to select a model. A strictly greater
participant-macro foreground Dice replaces the best model; ties retain it.
Patience counts completed validation events without improvement. Validation runs
at `--validate-every` completed epochs, at the final epoch, and at a step cap.
A partial final epoch can therefore have a complete validation result.

Available schedulers are `NoScheduler`, `step_lr` and `cosineWarmRestarts`.
StepLR advances after the last optimizer update of each training epoch. Cosine
restarts advance using fractional epoch progress after each optimizer update.
Losses, gradients, updated model tensors and optimizer tensors must be finite
before a batch is acknowledged as completed.

## Checkpoints and recovery

Each experiment uses a new directory outside the repository, source data and
weights. Fresh runs never overwrite it. Outputs include:

- `run.json` and `config.yaml`: experiment identity and resolved configuration.
- `checkpoints/state-*.pt`: immutable full resume states with model, optimizer,
  scheduler, Python/NumPy/Torch RNG, sampler position, counters and best-model pointer.
- `checkpoints/best-*.pt`: selected model weights, score and identity. These are
  model artifacts, not full resume states or official inference-package checkpoints.
- `latest.json`: atomically replaced pointer to the last completed resume file.
- `session-*/`: runtime/source provenance, per-step JSONL loss and sample-index
  events, complete validation JSON/CSVs and a session summary.

Read the `checkpoint` field of `latest.json` and pass that full file path as
`--resume`, repeating the same run ID, configuration and output directory:

```bash
python -m PedVINN.run_model \
  --plane axial --cfg /configs/axial-pilot.yaml \
  --data-root /data/pedvinn-preprocessed \
  --weights-root /weights/fastsurfer_vinn/v2.0.0 \
  --output-dir /experiments/pedvinn/axial-pilot-01 \
  --run-id axial-pilot-01 \
  --resume /experiments/pedvinn/axial-pilot-01/checkpoints/state-REPLACE.pt
```

The YAML must contain the same explicit settings used for the original run.
Resume checks the run identity, plane, configuration, dataset fingerprints,
pretrained checksum, Torch/NumPy versions, sampler counters and best artifact
checksum. Worker count, pinning and device are runtime choices excluded from the
configuration identity; identical numerical results across devices are not promised.
Resume files are trusted local artifacts and must never come from unknown sources.

Copy the entire experiment directory when relocating a run, preserving relative
checkpoint paths. Keep the prepared data and original pretrained weights available.
Do not resume an arbitrary orphan file left by an interrupted write: use the last
published pointer. Full checkpoint histories are retained; plan external storage
and a checkpoint interval appropriate to the actual pilot measurements.

`--pause-after-steps N` stops after N additional completed updates in that session
and is intended for recovery checks. It does not change experiment identity or
budgets. A pause immediately after an epoch's last batch preserves pending
validation, which runs on resume without repeating optimizer updates.
If a validation pass fails or reaches the time budget, it publishes no score;
recovery restarts the whole validation pass from its pre-validation checkpoint.

The time budget is cumulative active session time, including validation and I/O,
not wall time between sessions. Checks occur at operation/batch boundaries, so
an operation or final checkpoint can exceed the limit. The unchanged budget also
applies on resume. This is a soft stop, not a hard job termination mechanism.
Invalid losses/updates stop with an error and leave the previous published
checkpoint available; work since that checkpoint can be repeated on recovery.
An exclusive `.training.lock` prevents concurrent session writes. After a hard
process kill, verify that the recorded process is no longer running before
manually removing a stale lock. The runner never removes another session's lock.

## Validation scope before AWS

Local tests exercise tiny models, finite-update guards, early stopping, time/step
caps, full-volume validation failure, scheduler progress and exact CPU recovery
with dropout. A separate local synthetic pilot can load the official weights and
original VINN, train, validate, select a model and compare resumed weights with an
uninterrupted run. Synthetic inputs and all resulting weights/reports stay outside
Git. Such checks establish software behavior, not pediatric segmentation quality.

The Linux/H100 environment still needs verification when AWS is connected.
Measure real-data memory, throughput, checkpoint overhead and validation duration
there before fixing the formal run schedule. Three-plane inference fusion,
baseline evaluation, downstream FastSurfer-CC and study statistics remain separate
research steps. Local PedVINN tests are not part of the existing upstream GitHub
Linux test selection.
