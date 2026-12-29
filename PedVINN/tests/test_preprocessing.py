"""Preprocessing contracts using small synthetic FreeSurfer-style volumes."""

import csv
from dataclasses import asdict
from pathlib import Path

import h5py
import nibabel as nib
import numpy as np
import pytest

from FastSurferCNN.data_loader import data_utils as upstream
from PedVINN.data_loader.data_utils import file_sha256
from PedVINN.data_loader.manifest import ScanRecord
from PedVINN.data_loader.preprocessing import (
    load_pair,
    make_plane,
    mapping_identity,
    read_eligible_manifest,
    run_preprocessing,
    sample_weights,
    write_plane,
)
from PedVINN.generate_hdf5 import main
from PedVINN.prepare_data import write_rows

LIA = np.array([[-1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])


@pytest.fixture
def prepared(tmp_path):
    records = []
    for number, split in ((1, "training"), (2, "validation")):
        mri = tmp_path / "data" / split / f"sub-{number:03d}" / "mri"
        mri.mkdir(parents=True)
        image = np.arange(12**3, dtype=np.uint16).reshape(12, 12, 12).astype(np.uint8)
        label = np.zeros((12, 12, 12), dtype=np.int16)
        label[2:10, 2:10, 2:10] = 2
        label[5:8, 5:8, 5:8] = 41
        nocc = label.copy()
        label[4, 4, 4] = 251
        raw = mri / "raw.nii.gz"
        nib.save(nib.Nifti1Image(image, LIA), raw)
        for filename, values in (
            ("orig.mgz", image),
            ("aparc.DKTatlas+aseg.mgz", label),
            ("aseg.auto_noCCseg.mgz", nocc),
        ):
            nib.save(nib.MGHImage(values, LIA), mri / filename)
        records.append(
            ScanRecord(
                "ds000228",
                split,
                f"sub-{number:03d}",
                f"scan-{number}",
                raw,
                mri / "orig.mgz",
                mri / "aparc.DKTatlas+aseg.mgz",
                mri / "aseg.auto_noCCseg.mgz",
            )
        )
    # A held-out row whose images do not exist must never be opened by development preprocessing.
    records.append(ScanRecord("calgary", "test", "sub-999", "held-out", *([tmp_path / "absent"] * 4)))
    rows = []
    for scan in records:
        row = {key: str(value) for key, value in asdict(scan).items()}
        row.update(status="valid", issues="", image_sha256=file_sha256(scan.image_path) if scan.split != "test" else "")
        rows.append(row)
    manifest = tmp_path / "manifest.csv"
    write_rows(manifest, rows, list(rows[0]))
    return records, manifest


def rewrite(path, mutate):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    mutate(rows)
    write_rows(path, rows, list(rows[0]))


def test_mapping_matches_upstream_and_replaces_cc_without_mutating_inputs(prepared):
    records, _ = prepared
    scan = records[0]
    before = scan.label_path.read_bytes()
    volume = load_pair(scan)
    identity = mapping_identity()
    lut = upstream.read_classes_from_lut(str(Path(identity["lut_path"])))
    labels, sagittal = upstream.get_labels_from_lut(lut)
    expected = upstream.map_aparc_aseg2label(
        np.asanyarray(nib.load(scan.label_path).dataobj).copy(),
        labels,
        sagittal,
        upstream.unify_lateralized_labels(lut),
        np.asanyarray(nib.load(scan.nocc_path).dataobj),
    )
    assert np.array_equal(volume.targets, expected[0])
    assert np.array_equal(volume.sagittal_targets, expected[1])
    assert volume.cc_voxels == 1
    assert volume.targets[4, 4, 4] == list(labels).index(2)
    assert scan.label_path.read_bytes() == before
    assert identity["classes"] == {"axial": 79, "coronal": 79, "sagittal": 51}


@pytest.mark.parametrize(
    "plane,axis,transform",
    [("coronal", 2, lambda x: x), ("axial", 1, upstream.transform_axial), ("sagittal", 0, upstream.transform_sagittal)],
)
def test_thick_slice_channels_and_retained_source_indices(prepared, plane, axis, transform):
    records, _ = prepared
    volume = load_pair(records[0])
    samples = make_plane(volume, plane, "training")
    target = volume.sagittal_targets if plane == "sagittal" else volume.targets
    transformed = transform(target)
    expected_indices = np.flatnonzero(np.sum(transformed, axis=(0, 1)) > 50)
    assert np.array_equal(samples.indices, expected_indices)
    assert samples.source_axis == axis
    assert np.array_equal(samples.images[..., 3], np.transpose(transform(volume.image), (2, 0, 1)))
    assert np.array_equal(samples.images[0, ..., 0], samples.images[0, ..., 3])
    assert np.array_equal(samples.images[-1, ..., -1], samples.images[-1, ..., 3])
    assert samples.zooms == (1.0, 1.0)
    validation = make_plane(volume, plane, "validation")
    assert np.array_equal(validation.indices, np.arange(transformed.shape[2]))


def test_sparse_target_ids_have_correct_frequency_and_edge_weights():
    targets = np.zeros((4, 4, 4), dtype=np.uint8)
    targets[1:3] = 7
    targets[2, 1, 1] = 40
    ids, counts = np.unique(targets, return_counts=True)
    lookup = np.zeros(79)
    lookup[ids] = np.minimum(np.median(counts) / counts, 5)
    gradient = np.sqrt(sum(component**2 for component in np.gradient(targets))) > 0
    expected = lookup[targets] + 5 * gradient
    assert np.allclose(sample_weights(targets), expected)
    dense = np.indices((4, 4, 4))[0].astype(np.uint8)
    assert np.allclose(sample_weights(dense), upstream.create_weight_mask(dense, cortex_mask=False))


def test_official_cortical_cleanup_and_unknown_parcel_filling(prepared):
    scan = prepared[0][0]
    labels = np.zeros((12, 12, 12), dtype=np.int16)
    labels[1:5, 1:5, 1:5] = 1002
    labels[2, 2, 2] = 1000
    labels[7:11, 7:11, 7:11] = 2002
    labels[8, 8, 8] = 2000
    labels[5, 5, 5:9] = [80, 62, 85, 3]
    nib.save(nib.MGHImage(labels, LIA), scan.label_path)
    volume = load_pair(scan)
    mapping = mapping_identity()
    assert volume.targets[2, 2, 2] == mapping["labels"].index(1002)
    # Upstream relateralizes original 2002 voxels; a filled original 2000 voxel
    # follows the general cortical fusion rule instead.
    assert volume.targets[8, 8, 8] == mapping["labels"].index(1002)
    assert volume.targets[9, 9, 9] == mapping["labels"].index(2002)
    assert volume.sagittal_targets[2, 2, 2] == volume.sagittal_targets[8, 8, 8]
    assert volume.targets[5, 5, 5] == mapping["labels"].index(77)
    assert volume.targets[5, 5, 6] == mapping["labels"].index(41)
    assert np.all(volume.targets[5, 5, 7:9] == 0)


@pytest.mark.parametrize(
    "kind", ["unknown_label", "negative_label", "float_image", "orientation", "missing_nocc", "hash"]
)
def test_invalid_inputs_fail_explicitly(prepared, kind):
    records, _ = prepared
    scan = records[0]
    expected_hash = "0" * 64 if kind == "hash" else ""
    if kind in ("unknown_label", "negative_label"):
        data = np.asanyarray(nib.load(scan.label_path).dataobj).copy()
        data[0, 0, 0] = 9999 if kind == "unknown_label" else -1
        nib.save(nib.MGHImage(data, LIA), scan.label_path)
    elif kind == "float_image":
        nib.save(nib.MGHImage(np.ones((12, 12, 12), dtype=np.float32), LIA), scan.image_path)
    elif kind == "orientation":
        for path in (scan.image_path, scan.label_path, scan.nocc_path):
            original = nib.load(path)
            nib.save(nib.MGHImage(np.asanyarray(original.dataobj), np.eye(4)), path)
    elif kind == "missing_nocc":
        scan.nocc_path.unlink()
    with pytest.raises((ValueError, AssertionError)):
        load_pair(scan, expected_hash)


def test_no_remaining_training_slices_is_an_error(prepared):
    with pytest.raises(ValueError, match="slices"):
        make_plane(load_pair(prepared[0][0]), "coronal", "training", blank_threshold=10**9)


def test_manifest_selection_is_explicit_and_blocks_test_subjects(prepared):
    _, manifest = prepared
    selected = read_eligible_manifest(manifest, ["ds000228:sub-001"])
    assert len(selected) == 1 and selected[0][0].participant == "sub-001"
    assert len(read_eligible_manifest(manifest)) == 2
    with pytest.raises(ValueError, match="selection"):
        read_eligible_manifest(manifest, ["calgary:sub-999"])
    with pytest.raises(ValueError, match="selection"):
        read_eligible_manifest(manifest, ["ds000228:sub-001", "ds000228:sub-001"])


@pytest.mark.parametrize("kind", ["duplicate", "invalid", "excluded", "unknown_split"])
def test_rejects_ambiguous_or_ineligible_manifest_rows(prepared, kind):
    _, manifest = prepared

    def mutate(rows):
        if kind == "duplicate":
            rows.append(rows[0].copy())
        elif kind == "invalid":
            rows[0]["status"] = "invalid"
        elif kind == "excluded":
            rows[0]["exclusion_reason"] = "QC"
        else:
            rows[0]["split"] = "unknown"

    rewrite(manifest, mutate)
    with pytest.raises(ValueError):
        read_eligible_manifest(manifest)


def test_hdf5_rows_align_with_source_slice_metadata(prepared, tmp_path):
    scan = prepared[0][0]
    volume = load_pair(scan)
    samples = make_plane(volume, "axial", scan.split)
    path = tmp_path / "plane.h5"
    result = write_plane(path, samples, scan, volume, mapping_identity())
    with h5py.File(path) as handle:
        count = len(samples.indices)
        assert all(
            len(handle[key]) == count
            for key in (
                "orig_dataset",
                "aseg_dataset",
                "weight_dataset",
                "zoom_dataset",
                "subject",
                "scan_id",
                "slice_index",
            )
        )
        assert np.array_equal(handle["slice_index"][:], samples.indices)
        assert np.array_equal(handle["orig_dataset"][:, ..., 3], samples.images[samples.indices, ..., 3])
        assert handle.attrs["complete"]
        assert np.allclose(handle.attrs["source_affine"], LIA)
        assert handle["subject"].asstr()[0] == scan.participant
    assert result["samples"] == count
    with pytest.raises(FileExistsError):
        write_plane(path, samples, scan, volume, mapping_identity())


def test_complete_workflow_reconciles_samples_and_ignores_held_out(prepared, tmp_path):
    _, manifest = prepared
    output = tmp_path / "output"
    report = run_preprocessing(manifest, output)
    assert report["status"] == "passed"
    assert report["selected_references"] == report["completed_references"] == 2
    assert len(report["records"]) == 2
    assert len(list(output.glob("*/*.h5"))) == 6
    with (output / "samples.csv").open(encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == report["total_samples"]
    assert all("\\" not in row["h5_path"] for row in rows)
    assert {row["split"] for row in rows} == {"training", "validation"}
    assert (output / "preprocessed_manifest.csv").is_file()
    assert report["peak_rss_bytes"] >= report["initial_rss_bytes"] > 0
    assert report["hdf5_bytes"] > 0


def test_failures_are_accounted_and_no_ready_manifest_is_published(prepared, tmp_path):
    records, manifest = prepared
    records[0].nocc_path.unlink()
    output = tmp_path / "failed"
    report = run_preprocessing(manifest, output)
    assert report["status"] == "failed"
    assert report["completed_references"] == 1
    assert len(report["records"]) == 2
    assert not (output / "preprocessed_manifest.csv").exists()
    assert not (output / "samples.csv").exists()
    assert (output / "diagnostic_samples.csv").is_file()


def test_source_mutation_prevents_ready_index_publication(prepared, tmp_path, monkeypatch):
    from PedVINN.data_loader import preprocessing

    records, manifest = prepared
    original = preprocessing.write_plane

    def changed_source(*args, **kwargs):
        result = original(*args, **kwargs)
        if args[2].participant == records[0].participant:
            with records[0].nocc_path.open("ab") as handle:
                handle.write(b"changed")
        return result

    monkeypatch.setattr(preprocessing, "write_plane", changed_source)
    output = tmp_path / "mutation"
    report = run_preprocessing(manifest, output)
    assert report["status"] == "failed"
    assert any("changed during" in error for error in report["errors"])
    assert not (output / "preprocessed_manifest.csv").exists()


def test_cli_requires_explicit_scope_and_returns_success(prepared, tmp_path):
    _, manifest = prepared
    args = ["--manifest", str(manifest), "--output-dir", str(tmp_path / "cli"), "--subject", "ds000228:sub-001"]
    assert main(args) == 0
    assert main(args) == 1
    with pytest.raises(SystemExit):
        main(args[:-2])


@pytest.mark.parametrize("kind", ["repository", "existing", "source"])
def test_refuses_unsafe_outputs(prepared, tmp_path, kind):
    records, manifest = prepared
    output = tmp_path / "output"
    if kind == "repository":
        output = Path(__file__).parents[1] / "generated"
    elif kind == "existing":
        output.mkdir()
    else:
        output = records[0].image_path.parent / "generated"
    with pytest.raises((ValueError, FileExistsError)):
        run_preprocessing(manifest, output)
