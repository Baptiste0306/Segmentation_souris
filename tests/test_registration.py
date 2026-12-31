import json

import nibabel as nib
import numpy as np
import pytest

from src.registration import Registration, filter_organs, register_cohort
from src.rigid import dice, organ_masks, project, register, rigid_matrix


def anatomy():
    labels = np.zeros((44, 44, 64), np.uint8)
    labels[15:26, 13:27, 38:49] = 2
    labels[19:24, 15:23, 8:16] = 1
    labels[10:20, 15:23, 22:30] = 4
    return labels


def test_physical_coordinates_and_cache(tmp_path):
    labels = anatomy()
    affine = np.diag([0.5, 0.5, 0.5, 1])
    flipped = affine.copy()
    flipped[1, 1] = -0.5
    flipped[:3, 3] = [2, 21.5, -1]
    paths = {m: tmp_path / f"{m}.nii.gz" for m in ("ref", "other")}
    nib.save(nib.Nifti1Image(labels, affine), paths["ref"])
    nib.save(nib.Nifti1Image(labels[:, ::-1], flipped), paths["other"])
    cfg = Registration(input_dir=tmp_path, output=tmp_path, reference="ref", scans=paths,
                       weights={"lung": 1, "bladder": 1}, spacing_mm=0.5, steps=[(1, 5)], max_sweeps=2)
    result = register_cohort(cfg, paths)["other"]
    assert result["before"]["liver"] < 1
    assert result["after"]["liver"] == result["objective_after"] == 1
    assert result["after"]["heart"] is None
    np.testing.assert_allclose(result["translation_mm"], [-2, 0, 1])
    path = next((tmp_path / "transforms").glob("*.json"))
    stamp = path.stat().st_mtime_ns
    assert register_cohort(cfg, paths)["other"] == json.loads(path.read_text())
    assert path.stat().st_mtime_ns == stamp
    cfg.weights = {"lung": 1}
    register_cohort(cfg, paths)
    assert len(list(path.parent.glob("*.json"))) == 2


def test_rotation_and_dice():
    labels = anatomy()
    grid = (labels.shape, np.eye(4))
    transform = rigid_matrix(np.array([0, 0, 0, 16, 0, 0]), np.array([20, 20, 27]))
    moving = project(labels, grid[1], grid, transform)
    fixed, mobile = organ_masks(labels), organ_masks(moving)
    result = register(fixed, mobile, grid[1], {"lung": 1, "bladder": 1}, [(1, 8), (0.5, 2)], 6)
    assert result["objective_after"] > 0.9
    matrix = np.array(result["matrix"])
    assert np.linalg.det(matrix[:3, :3]) == pytest.approx(1)
    aligned = project(moving, grid[1], grid, matrix)
    overlap = ((labels == 2) & (aligned == 2)).sum()
    assert result["after"]["lung"] == 2 * overlap / ((labels == 2).sum() + (aligned == 2).sum())
    with pytest.raises(ValueError, match="heart"):
        register(fixed, mobile, grid[1], {"heart": 1}, [(1, 2)], 2)


def test_out_of_field_is_not_dropped():
    mask = organ_masks(np.ones((10, 10, 10), dtype=np.uint8))["bladder"]
    transform = np.eye(4)
    transform[0, 3] = 5
    assert dice(mask, mask, transform) == 0.5


def test_body_filter_in_native_coordinates(tmp_path):
    ct = np.full((48, 48, 72), -1000, dtype=np.int16)
    ct[5:40, 4:32, 8:60] = 50
    labels = np.zeros_like(ct, dtype=np.uint8)
    labels[20, 14, 33] = 2
    labels[20, 43, 33] = 4
    affine = np.diag([0.3, -0.3, 0.3, 1])
    affine[:3, 3] = [-5, 6, 8]
    raw = tmp_path / "raw.nii.gz"
    nib.save(nib.Nifti1Image(ct, affine), tmp_path / "ct.nii.gz")
    nib.save(nib.Nifti1Image(labels, affine), raw)
    cfg = Registration(input_dir=tmp_path, output=tmp_path, reference="ref",
                       scans={"ref": "ct.nii.gz", "other": "other.nii.gz"},
                       weights={"lung": 1}, spacing_mm=0.2, steps=[(1, 5)], max_sweeps=2)
    result = nib.load(filter_organs(cfg, {"ref": raw})["ref"])
    np.testing.assert_allclose(result.affine, affine)
    np.testing.assert_array_equal(nib.load(raw).dataobj, labels)
    labels[20, 43, 33] = 0
    np.testing.assert_array_equal(result.dataobj, labels)
