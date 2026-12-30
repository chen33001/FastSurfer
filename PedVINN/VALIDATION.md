# Complete-volume validation and checkpoint-selection score

This stage scores a single plane using its original target ordering: 79 classes for
axial/coronal, 51 for sagittal, including background. It consumes the exhaustive
[validation loader](DATA_LOADING.md) and the caller's model.
Fused anatomical evaluation and paired-bootstrap statistics belong to later stages.

## Score definition

For each expected validation participant:

1. Predict every source slice, remove padding with the recorded valid shape, and
   verify the source scan, geometry, mapping version, and slice identity.
2. Accumulate integer intersection/reference/prediction counts across the complete
   source volume. Compute per-structure Dice only after all slices are present.
3. Exclude background. Include each foreground structure whose reference count is
   positive, with equal structure weight. Reference-present/prediction-empty Dice is zero.
4. Omit reference-empty structures from the primary mean for both models, retaining
   their predicted false-positive volume in mm3, including zero when both are empty.
5. Average structures within each participant, then average participants equally.

Missing, duplicated, malformed, or incomplete volumes raise errors. A background-only
reference also raises an error because it provides no eligible foreground selection
score. No participant is silently removed to obtain a score. The reference determines
the eligible structure set, independently of model predictions.

The implementation uses int64 reference-by-prediction counts. They are additive across
slices and exactly equivalent to counting voxels in reconstructed 3D volumes. This
avoids holding all-volume logits and repeatedly scanning every pair of classes.
Synthetic tests compare the resulting Dice with upstream `dice_score` on nonempty
structures. The unmodified upstream binary Dice remains the numerical reference;
the participant aggregation and empty-reference rules are PedVINN-specific.

`reconstruct_volume` can also restore a complete, arbitrarily ordered stack of
unpadded slices to the original source array. Its non-cubic tests verify all three
upstream transforms. The recorded source affine remains the physical-space transform.

## Evaluate a model

Run from the FastSurfer checkout in the preprocessing environment. The caller places
the model on its selected device and supplies its own validated experiment weights:

```python
from PedVINN.data_loader.dataset import PedVINNDataset
from PedVINN.data_loader.loader import get_dataloader
from PedVINN.validation import validate_plane, write_validation_report

dataset = PedVINNDataset("/reports/preprocessing-run01", "axial", "validation")
loader, _ = get_dataloader(dataset, batch_size=4, num_workers=2)
model = model.to("cuda:0")  # Existing VINN model for this plane.
report = validate_plane(model, loader, device="cuda:0")
write_validation_report(report, "/reports/validation/axial-epoch0001")
```

Batch size and worker count above illustrate the API; formal settings remain pilot
decisions. Put multiprocessing script entry points inside `if __name__ == "__main__":`.
The model must return finite logits in the configured class space and padded image
shape. Inference runs in eval/inference mode, restoring every module's prior training
flag even on failure. CUDA requests fail when unavailable. A CPU model can use `device="cpu"`.

The returned report records the criterion version, plane, dataset/mapping fingerprints,
class order, participant count, complete slice coverage, per-participant and per-structure
results, geometry, and time. False-positive physical volume uses the absolute determinant
of the source affine. Plane scores are compared only within the same plane, frozen
dataset, target ordering, and experiment configuration.

## Choose the best checkpoint

```python
from PedVINN.utils.metrics import is_improvement

if is_improvement(report["mean_dice"], training_state.best_score):
    training_state.best_score = report["mean_dice"]
    # Save this experiment's model/optimizer/scheduler/state as its best checkpoint.
```

The first finite score in [0,1] is accepted when `best_score` is None. Later scores
must be strictly greater; ties retain the incumbent. Invalid or adult-training scores
outside [0,1] are rejected. Fresh initialization already resets the adult checkpoint's
best score to None. Keep the training-state update and checkpoint save at a completed
validation boundary in the forthcoming Trainer integration. Validation frequency,
early-stopping patience, and training limits remain to be fixed there.

## External reports and verification scope

`write_validation_report` publishes `summary.json`, `participants.csv`, and
`structures.csv` in a new directory outside Git. It checks finite, consistent completed
results and refuses existing directories. Undefined reference-empty Dice is JSON null
or an empty CSV field with `included=false`; it is never presented as a perfect score.
The reports contain participant information and must remain outside version control.

Automated checks cover numerical equivalence, unequal slice/participant weighting,
padding, missing/repeated slices, geometry, class spaces, failure-mode restoration,
and best-score ties/invalid values. A reference-replay oracle can check real HDF5
data flow; its perfect overlap is an implementation test, not model performance.
Adult-baseline/fine-tuned evaluation, Linux/H100 execution, and formal checkpoint
selection are subsequent experiment work.
