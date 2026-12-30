"""Shared synthetic preprocessing shards; no study participant data."""

import csv
import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from PedVINN.config.defaults import PLANES
from PedVINN.prepare_data import write_rows


@pytest.fixture
def shards(tmp_path):
    root = tmp_path / "preprocessed"
    root.mkdir()
    lut_path = Path(__file__).parents[2] / "FastSurferCNN/config/FastSurfer_ColorLUT.tsv"
    with lut_path.open(encoding="utf-8", newline="") as handle:
        lut = list(csv.DictReader(handle, delimiter="\t"))
    labels = [int(row["ID"]) for row in lut]
    sagittal = [int(row["ID"]) for row in lut if not row["LabelName"].startswith(("Left-", "ctx-rh"))]
    mapping = {"fingerprint": "a" * 64, "labels": labels, "sagittal_labels": sagittal}
    rows, records = [], []
    affine = np.array([[-1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    for case, (source, split, count) in enumerate(
        (
            ("ds000228", "training", 2),
            ("ds000228", "training", 5),
            ("calgary", "training", 11),
            ("ds000228", "validation", 16),
        )
    ):
        participant = f"sub-{case + 1:03d}"
        record = {
            "dataset": source,
            "split": split,
            "participant": participant,
            "scan_id": f"scan-{case}",
            "status": "passed",
            "planes": [],
        }
        folder = root / f"{case:06d}"
        folder.mkdir()
        for plane in PLANES:
            path = folder / f"{plane}.h5"
            axis = {"axial": 1, "coronal": 2, "sagittal": 0}[plane]
            ids = sagittal if plane == "sagittal" else labels
            with h5py.File(path, "w") as handle:
                handle.attrs.update(
                    format="PedVINN.preprocessing.v1",
                    complete=True,
                    dataset=source,
                    split=split,
                    participant=participant,
                    scan_id=f"scan-{case}",
                    plane=plane,
                    source_axis=axis,
                    source_shape=(16, 16, 16),
                    source_affine=affine,
                    source_zooms=(1.0, 1.0, 1.0),
                    mapping_fingerprint=mapping["fingerprint"],
                    target_ids=json.dumps(ids),
                    source_hashes=json.dumps({key: "b" * 64 for key in ("image_path", "label_path", "nocc_path")}),
                )
                image = np.zeros((count, 16, 16, 7), dtype=np.uint8)
                image[:] = np.arange(count, dtype=np.uint8)[:, None, None, None] + 32 * (case + 1)
                handle.create_dataset("orig_dataset", data=image)
                handle.create_dataset("aseg_dataset", data=np.ones((count, 16, 16), dtype=np.uint8))
                handle.create_dataset("weight_dataset", data=np.ones((count, 16, 16), dtype=np.float32))
                handle.create_dataset("zoom_dataset", data=np.ones((count, 2)))
                handle.create_dataset("slice_index", data=np.arange(count))
                for key, value in (("subject", participant), ("scan_id", f"scan-{case}")):
                    handle.create_dataset(key, data=[value] * count, dtype=h5py.string_dtype("utf-8"))
            rows.append(
                {key: record[key] for key in ("dataset", "split", "participant", "scan_id")}
                | {
                    "plane": plane,
                    "h5_path": path.relative_to(root).as_posix(),
                    "samples": count,
                    "source_axis": axis,
                    "mapping_fingerprint": mapping["fingerprint"],
                }
            )
            record["planes"].append({"plane": plane, "samples": count})
        records.append(record)
    write_rows(root / "preprocessed_manifest.csv", rows, list(rows[0]))
    report = {
        "format": "PedVINN.preprocessing.v1",
        "status": "passed",
        "errors": [],
        "records": records,
        "mapping": mapping,
        "selected_references": 4,
        "completed_references": 4,
        "total_samples": sum(row["samples"] for row in rows),
    }
    (root / "summary.json").write_text(json.dumps(report), encoding="utf-8")
    return root
