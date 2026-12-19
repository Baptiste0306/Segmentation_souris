from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import torch

from src.config import load_config
from src.preprocessing import inspect_volume, load_volume, preprocess_volume, save_segmentation


def write_volume(tmp_path: Path, data: np.ndarray, affine: np.ndarray) -> Path:
    image = nib.Nifti1Image(data.astype(np.float32), affine)
    image.header.set_xyzt_units("mm")
    path = tmp_path / "ct.nii.gz"
    nib.save(image, path)
    return path


def test_hu_clip_and_normalization_without_resize(tmp_path: Path) -> None:
    data = np.array([-2000, -1000, 0, 2000, 5000, 6000], dtype=np.float32)
    data = np.broadcast_to(data[:, None, None], (6, 3, 4)).copy()
    path = write_volume(tmp_path, data, np.diag([0.2, 0.2, 0.2, 1]))
    prepared = preprocess_volume(path, load_config().preprocessing)
    assert tuple(prepared.tensor.shape) == (1, 6, 3, 4)
    assert prepared.tensor.dtype == torch.float32
    np.testing.assert_allclose(prepared.tensor[0, :, 0, 0], [0, 0, 1 / 6, 0.5, 1, 1], atol=1e-6)


def test_isotropic_spacing_preserves_orientation_and_extent(tmp_path: Path) -> None:
    # Axis permutation + inversion: no hidden RAS reorientation.
    affine = np.array([[0, -0.1, 0, 12], [0.1, 0, 0, -7], [0, 0, 0.3, 4], [0, 0, 0, 1.]])
    path = write_volume(tmp_path, np.full((11, 13, 9), -500), affine)
    prepared = preprocess_volume(path, load_config().preprocessing)
    np.testing.assert_allclose(nib.affines.voxel_sizes(prepared.affine), [0.2] * 3)
    assert nib.aff2axcodes(prepared.affine) == nib.aff2axcodes(affine)
    np.testing.assert_allclose(prepared.affine[:3, 3], affine[:3, 3], atol=1e-6)
    assert tuple(prepared.tensor.shape[1:]) == (6, 7, 13)
    np.testing.assert_allclose(prepared.tensor, 500 / 6000, atol=1e-6)


def test_reprojection_uses_world_coordinates_and_preserves_header(tmp_path: Path) -> None:
    angle = 0.25
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1.]])
    affine = np.eye(4)
    affine[:3, :3] = rotation @ np.diag([0.1, 0.1, 0.1])
    affine[:3, 3] = [12, -9, 3]
    path = write_volume(tmp_path, np.full((21, 21, 21), -900), affine)
    prepared = preprocess_volume(path, load_config().preprocessing)
    indices = np.indices(prepared.tensor.shape[1:])[0]
    labels = np.where(indices >= 5, 7, 0).astype(np.uint8)
    output = save_segmentation(labels, prepared, tmp_path / "seg.nii.gz")
    saved = nib.load(output)
    assert saved.shape == (21, 21, 21)
    np.testing.assert_allclose(saved.affine, prepared.original.affine)
    assert saved.get_data_dtype() == np.uint8
    assert saved.header.get_xyzt_units() == prepared.original.header.get_xyzt_units()
    assert saved.get_qform(coded=True)[1] == prepared.original.get_qform(coded=True)[1]
    assert saved.get_sform(coded=True)[1] == prepared.original.get_sform(coded=True)[1]
    restored = np.asarray(saved.dataobj)
    assert restored[2, 10, 10] == 0
    assert restored[18, 10, 10] == 7
    assert set(np.unique(restored)) == {0, 7}


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_nonfinite_intensities_rejected(tmp_path: Path, value: float) -> None:
    data = np.zeros((3, 3, 3))
    data[0, 0, 0] = value
    path = write_volume(tmp_path, data, np.eye(4))
    with pytest.raises(ValueError, match="NaN"):
        inspect_volume(load_volume(path))


def test_4d_rejected(tmp_path: Path) -> None:
    path = write_volume(tmp_path, np.zeros((3, 3, 3, 2)), np.eye(4))
    with pytest.raises(ValueError, match="3D"):
        load_volume(path)


def test_hu_scaling_from_nifti_header(tmp_path: Path) -> None:
    image = nib.Nifti1Image(np.full((3, 3, 3), 500, dtype=np.int16), np.diag([0.2, 0.2, 0.2, 1]))
    image.header.set_xyzt_units("mm")
    image.header.set_slope_inter(2, -2000)
    path = tmp_path / "scaled.nii.gz"
    nib.save(image, path)
    prepared = preprocess_volume(path, load_config().preprocessing)
    np.testing.assert_allclose(prepared.tensor, 0, atol=1e-6)


def test_invalid_labels_rejected(tmp_path: Path) -> None:
    path = write_volume(tmp_path, np.full((3, 3, 3), -900), np.diag([0.2, 0.2, 0.2, 1]))
    prepared = preprocess_volume(path, load_config().preprocessing)
    with pytest.raises(ValueError, match="Labels"):
        save_segmentation(np.full((3, 3, 3), 0.5), prepared, tmp_path / "seg.nii.gz")
