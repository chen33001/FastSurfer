"""Data-selection and validation contracts, using synthetic MRI files only."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from PedVINN.data_loader.data_utils import validate_scans
from PedVINN.data_loader.manifest import build_manifest, reference_scan
from PedVINN.prepare_data import main, prepare_data


def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


@pytest.fixture
def cohort(tmp_path):
    root = tmp_path / "data"
    rows = []
    for number, split in ((1, "training"), (2, "validation"), (3, "training")):
        participant = f"sub-{number:03d}"
        filename = f"{participant}_ses-1_T1w.nii.gz"
        relative = Path(participant) / "ses-1" / "anat" / filename
        raw = root / "raw" / "ds000228_split" / split / relative
        raw.parent.mkdir(parents=True, exist_ok=True)
        data = np.full((8, 8, 8), number, dtype=np.uint8)
        nib.save(nib.Nifti1Image(data, np.eye(4)), raw)
        scan_id = f"{participant}_ses-1_{participant}_ses-1_T1w"
        mri = root / "freesurfer" / "ds000228" / split / scan_id / "mri"
        mri.mkdir(parents=True)
        for name in ("orig.mgz", "aparc.DKTatlas+aseg.mgz", "aseg.auto_noCCseg.mgz"):
            nib.save(nib.MGHImage(data, np.eye(4)), mri / name)
        rows.append(
            {
                "dataset": "ds000228",
                "participant": participant,
                "split": split,
                "image": "C:\\old_location\\" + str(relative).replace("/", "\\"),
            }
        )
    manifest = write_csv(root / "raw" / "ds000228_split" / "participant_manifest.csv", rows)
    exclusions = write_csv(
        tmp_path / "exclusions.csv",
        [
            {
                "dataset": "ds000228",
                "participant": "sub-003",
                "split": "training",
                "fs_scan": "sub-003_ses-1_sub-003_ses-1_T1w",
                "exclusion_reason": "fixed QC exclusion",
            }
        ],
    )
    return root, manifest, exclusions, rows


def scans(cohort):
    root, manifest, exclusions, _ = cohort
    return build_manifest(root, exclusions, {"ds000228": manifest})


def test_uses_manifest_reference_and_preserves_exclusions(cohort):
    root, _, _, _ = cohort
    extra = root / "raw/ds000228_split/training/sub-001/ses-2/anat"
    extra.mkdir(parents=True)
    nib.save(nib.Nifti1Image(np.ones((8, 8, 8), dtype=np.uint8), np.eye(4)), extra / "later_T1w.nii.gz")
    records = scans(cohort)
    assert len(records) == 3
    assert all("ses-1" in record.raw_image.parts for record in records)
    assert {record.participant for record in records if record.exclusion_reason} == {"sub-003"}


def test_rejects_cross_split_participant(cohort):
    _, manifest, _, rows = cohort
    write_csv(manifest, rows + [{**rows[0], "split": "validation"}])
    with pytest.raises(ValueError, match="participant"):
        scans(cohort)


def test_rejects_duplicate_reference(cohort):
    _, manifest, _, rows = cohort
    write_csv(manifest, rows + [rows[0]])
    with pytest.raises(ValueError, match="participant"):
        scans(cohort)


@pytest.mark.parametrize("image", ["sub-001/../escape.nii.gz", "sub-other/anat/image.nii.gz", "sub-001/anat/image.txt"])
def test_rejects_unsafe_or_mismatched_reference(cohort, image):
    _, manifest, _, rows = cohort
    write_csv(manifest, [{**rows[0], "image": image}, *rows[1:]])
    with pytest.raises(ValueError):
        scans(cohort)


def test_rejects_unknown_exclusion(cohort):
    _, _, exclusions, _ = cohort
    write_csv(
        exclusions,
        [
            {
                "dataset": "ds000228",
                "participant": "sub-999",
                "split": "training",
                "fs_scan": "missing",
                "exclusion_reason": "QC",
            }
        ],
    )
    with pytest.raises(ValueError, match="exclusion"):
        scans(cohort)


def test_rejects_exclusion_for_a_different_scan(cohort):
    _, _, exclusions, _ = cohort
    write_csv(
        exclusions,
        [
            {
                "dataset": "ds000228",
                "participant": "sub-003",
                "split": "training",
                "fs_scan": "later_scan",
                "exclusion_reason": "QC",
            }
        ],
    )
    with pytest.raises(ValueError, match="exclusion"):
        scans(cohort)


def test_rejects_ambiguous_split(cohort):
    _, manifest, _, rows = cohort
    write_csv(manifest, [{**rows[0], "split": "unknown"}, *rows[1:]])
    with pytest.raises(ValueError, match="split"):
        scans(cohort)


def test_rejects_empty_or_malformed_manifest(cohort):
    _, manifest, _, _ = cohort
    write_csv(manifest, [], ["participant", "split", "image"])
    with pytest.raises(ValueError, match="empty"):
        scans(cohort)
    write_csv(manifest, [{"participant": "sub-001"}])
    with pytest.raises(ValueError, match="columns"):
        scans(cohort)


def test_excluded_missing_outputs_are_not_reincluded(cohort):
    records = scans(cohort)
    excluded = next(record for record in records if record.exclusion_reason)
    excluded.label_path.unlink()
    result = validate_scans(records)
    assert [row.status for row in result].count("valid") == 2
    assert next(row for row in result if row.scan == excluded).status == "excluded"


def test_missing_included_image_is_reported(cohort):
    records = scans(cohort)
    records[0].image_path.unlink()
    result = validate_scans(records)
    assert result[0].status == "invalid"
    assert any("orig.mgz" in issue for issue in result[0].issues)


def test_affine_mismatch_is_reported(cohort):
    records = scans(cohort)
    affine = np.eye(4)
    affine[0, 3] = 4
    nib.save(nib.MGHImage(np.ones((8, 8, 8), dtype=np.uint8), affine), records[0].label_path)
    assert validate_scans(records)[0].status == "invalid"


def test_non_1mm_image_is_reported(cohort):
    records = scans(cohort)
    nib.save(nib.MGHImage(np.ones((8, 8, 8), dtype=np.uint8), np.diag([2, 2, 2, 1])), records[0].image_path)
    assert validate_scans(records)[0].status == "invalid"


def test_byte_identical_images_flag_both_participants(cohort):
    records = scans(cohort)
    included = [record for record in records if not record.exclusion_reason]
    included[1].image_path.write_bytes(included[0].image_path.read_bytes())
    result = validate_scans(records)
    assert [row.status for row in result].count("invalid") == 2
    assert all(any("duplicate" in issue for issue in row.issues) for row in result if row.status == "invalid")


def test_writes_external_manifest_and_full_accounting(cohort, tmp_path):
    root, manifest, exclusions, _ = cohort
    output = tmp_path / "reports"
    report = prepare_data(root, exclusions, output, {"ds000228": manifest}, {"training": 1, "validation": 1})
    assert report["errors"] == []
    with (output / "manifest.csv").open(encoding="utf-8-sig") as handle:
        assert len(list(csv.DictReader(handle))) == 2
    with (output / "validation.csv").open(encoding="utf-8-sig") as handle:
        assert len(list(csv.DictReader(handle))) == 3
    assert json.loads((output / "summary.json").read_text())["counts"]["excluded"] == 1


def test_count_mismatch_does_not_publish_training_manifest(cohort, tmp_path):
    root, manifest, exclusions, _ = cohort
    output = tmp_path / "mismatch"
    report = prepare_data(root, exclusions, output, {"ds000228": manifest}, {"training": 99})
    assert report["errors"]
    assert (output / "validation.csv").exists()
    assert not (output / "manifest.csv").exists()


def test_invalid_geometry_does_not_publish_training_manifest(cohort, tmp_path):
    root, manifest, exclusions, _ = cohort
    scans(cohort)[0].nocc_path.write_bytes(b"broken")
    output = tmp_path / "invalid"
    report = prepare_data(root, exclusions, output, {"ds000228": manifest})
    assert report["counts"]["invalid"] == 1
    assert not (output / "manifest.csv").exists()


def test_refuses_repository_output(cohort):
    root, manifest, exclusions, _ = cohort
    with pytest.raises(ValueError, match="repository"):
        prepare_data(root, exclusions, Path(__file__).parents[1] / "generated", {"ds000228": manifest})


def test_refuses_output_inside_source_data(cohort):
    root, manifest, exclusions, _ = cohort
    with pytest.raises(ValueError, match="source data"):
        prepare_data(root, exclusions, root / "reports", {"ds000228": manifest})


def test_refuses_to_overwrite_existing_report_directory(cohort, tmp_path):
    root, manifest, exclusions, _ = cohort
    output = tmp_path / "existing"
    output.mkdir()
    with pytest.raises(FileExistsError):
        prepare_data(root, exclusions, output, {"ds000228": manifest})


def test_cli_runs_the_complete_validation_workflow(cohort, tmp_path):
    root, manifest, exclusions, _ = cohort
    output = tmp_path / "cli"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "PedVINN.prepare_data",
            "--data-root",
            str(root),
            "--exclusions",
            str(exclusions),
            "--output-dir",
            str(output),
            "--manifest",
            f"ds000228={manifest}",
            "--expect",
            "training=1",
            "validation=1",
        ],
        cwd=Path(__file__).parents[2],
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr + completed.stdout
    assert (output / "manifest.csv").exists()


def test_rejects_conflicting_split_in_reference_path(cohort):
    _, manifest, _, rows = cohort
    write_csv(manifest, [{**rows[0], "image": "validation/" + rows[0]["image"]}, *rows[1:]])
    with pytest.raises(ValueError, match="split"):
        scans(cohort)


def test_rejects_duplicate_csv_headers(cohort):
    _, manifest, _, _ = cohort
    manifest.write_text("participant,split,image,image\nsub-001,training,x,y\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        scans(cohort)


def test_accepts_explicit_empty_exclusion_list(cohort):
    _, _, exclusions, _ = cohort
    write_csv(exclusions, [], ["dataset", "split", "participant", "fs_scan", "exclusion_reason"])
    assert len(scans(cohort)) == 3
    assert all(not record.exclusion_reason for record in scans(cohort))


def test_rejects_conflicting_dataset_metadata(cohort):
    _, manifest, _, rows = cohort
    write_csv(manifest, [{**rows[0], "dataset": "ds003604"}, *rows[1:]])
    with pytest.raises(ValueError, match="dataset"):
        scans(cohort)


def test_rejects_duplicate_normalized_count_names(cohort, tmp_path):
    root, manifest, exclusions, _ = cohort
    with pytest.raises(ValueError, match="Duplicate"):
        prepare_data(root, exclusions, tmp_path / "report", {"ds000228": manifest}, {"train": 1, "training": 2})


def test_calgary_uses_declared_copied_reference_layout(tmp_path):
    row = {
        "dataset": "calgary_old",
        "participant": "10002",
        "split": "training",
        "image": "old/T1/10002/PS14_007/PS14_007.nii.gz",
        "copied_image": "training/sub-10002/ses-02/anat/PS14_007.nii.gz",
    }
    record = reference_scan(tmp_path, "calgary", row)
    assert record.scan_id == "sub-10002_ses-02_PS14_007"
    assert record.raw_image == tmp_path / "raw/calgary/training/sub-10002/ses-02/anat/PS14_007.nii.gz"


@pytest.mark.parametrize("dtype,shape", [(np.float32, (8, 8, 8)), (np.uint8, (7, 8, 8))])
def test_rejects_noninteger_labels_and_shape_mismatch(cohort, dtype, shape):
    records = scans(cohort)
    nib.save(nib.MGHImage(np.ones(shape, dtype=dtype), np.eye(4)), records[0].label_path)
    assert validate_scans(records)[0].status == "invalid"


@pytest.mark.parametrize("expect,code", [("training=1", 0), ("training=99", 1), ("training=no", 1)])
def test_main_returns_status_and_supports_skipping_hash(cohort, tmp_path, expect, code):
    root, manifest, exclusions, _ = cohort
    output = tmp_path / "main-output"
    args = [
        "--data-root",
        str(root),
        "--exclusions",
        str(exclusions),
        "--output-dir",
        str(output),
        "--manifest",
        f"ds000228={manifest}",
        "--expect",
        expect,
        "--skip-image-hash",
    ]
    assert main(args) == code
    assert (output / "manifest.csv").exists() == (code == 0)
