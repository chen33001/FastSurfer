"""Validate selected FreeSurfer inputs without modifying images or labels."""

import hashlib
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

import nibabel as nib
import numpy as np

from PedVINN.data_loader.manifest import ScanRecord


@dataclass(frozen=True)
class ScanValidation:
    """An explicit outcome for every selected reference, including exclusions."""

    scan: ScanRecord
    issues: tuple[str, ...] = ()
    image_sha256: str = ""

    @property
    def status(self) -> str:
        """Return excluded, invalid or valid without silently changing selection."""
        return "excluded" if self.scan.exclusion_reason else "invalid" if self.issues else "valid"


def file_sha256(path: Path) -> str:
    """Hash file bytes for reproducible inputs and exact-duplicate checks."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def validate_scan(scan: ScanRecord, hash_images: bool = True) -> ScanValidation:
    """Check headers and same-grid 1 mm pairing, not anatomical label accuracy.

    This intentionally does not rerun full-volume CRC/voxel QC already performed
    in the external technical-QC stage, or inspect excluded image contents.
    """
    if scan.exclusion_reason:
        return ScanValidation(scan)
    issues = []
    paths = (scan.raw_image, scan.image_path, scan.label_path, scan.nocc_path)
    for path in paths:
        if not path.is_file() or path.stat().st_size == 0:
            issues.append(f"Missing or empty file: {path}")
    if issues:
        return ScanValidation(scan, tuple(issues))
    try:
        image = nib.load(scan.image_path)
        volumes = [image, nib.load(scan.label_path), nib.load(scan.nocc_path)]
        for path, volume in zip(paths[1:], volumes, strict=True):
            if len(volume.shape) != 3 or min(volume.shape) <= 0:
                issues.append(f"Expected a nonempty 3D volume: {path}")
            if not np.isfinite(volume.affine).all():
                issues.append(f"Non-finite affine: {path}")
            if volume.shape != image.shape or not np.allclose(volume.affine, image.affine, atol=1e-4, rtol=1e-6):
                issues.append(f"Geometry differs from orig.mgz: {path}")
            if path != scan.image_path and volume.get_data_dtype().kind not in "iu":
                issues.append(f"Reference labels must have integer dtype: {path}")
        if not np.allclose(image.header.get_zooms()[:3], (1, 1, 1), atol=1e-4, rtol=1e-6):
            issues.append(f"Expected 1 mm conformed image: {scan.image_path}")
        digest = file_sha256(scan.image_path) if hash_images and not issues else ""
    except (OSError, EOFError, ValueError, nib.filebasedimages.ImageFileError) as exc:
        issues.append(f"Cannot read selected image headers: {exc}")
        digest = ""
    return ScanValidation(scan, tuple(issues), digest)


def validate_scans(records: list[ScanRecord], hash_images: bool = True) -> list[ScanValidation]:
    """Validate all records and flag every occurrence of byte-identical inputs."""
    results = [validate_scan(record, hash_images) for record in records]
    hashes = defaultdict(list)
    for index, result in enumerate(results):
        if result.image_sha256:
            hashes[result.image_sha256].append(index)
    for indices in hashes.values():
        if len(indices) > 1:
            for index in indices:
                result = results[index]
                results[index] = replace(result, issues=(*result.issues, "Byte-identical duplicate orig.mgz input"))
    return results
