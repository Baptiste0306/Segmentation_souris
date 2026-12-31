"""Géométrie du crop et sélection des points par le masque corporel."""
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from src.benchmark_data import load_benchmark, prepare_pair
from src.dino import volume_grid
from src.preprocessing.crop import crop_image


def test_common_crop_preserves_values_and_affine() -> None:
    affine = np.diag([.2, .2, .2, 1])
    for shape in ((12, 14, 16), (14, 16, 18)):
        data = np.ones(shape, dtype=np.float32)
        data[3, 5, 6] = -1000
        image = crop_image(nib.Nifti1Image(data, affine), ((2, 10), (4, 12), (5, 15)))
        assert image.shape == (8, 8, 10)
        np.testing.assert_allclose(image.affine[:3, 3], [.4, .8, 1])
        np.testing.assert_array_equal(image.dataobj, data[2:10, 4:12, 5:15])


def test_common_crop_trims_larger_volume() -> None:
    affine = np.diag([.2, .2, .2, 1])
    data = np.arange(1000, dtype=np.float32).reshape(10, 10, 10)
    image = crop_image(nib.Nifti1Image(data, affine), ((3, 7), (3, 7), (3, 7)))
    np.testing.assert_allclose(image.affine[:3, 3], [.6, .6, .6])
    np.testing.assert_array_equal(image.dataobj, data[3:7, 3:7, 3:7])
    with pytest.raises(ValueError):
        crop_image(nib.Nifti1Image(data, affine), ((0, 11), (0, 5), (0, 5)))


def test_full_grid_includes_air() -> None:
    shape = (12, 12, 12)
    xyz = volume_grid(shape, 2)
    assert xyz.shape == (216, 3)
    volume = np.full(shape, -1000, dtype=np.float32)
    volume[4:8, 4:8, 4:8] = 100
    assert (volume[tuple(xyz.T)] == -1000).any()
    assert (volume[tuple(xyz.T)] == 100).any()


def test_prepare_with_body_mask(tmp_path: Path) -> None:
    cfg = load_benchmark()
    cfg.input_dir = tmp_path / 'input'
    cfg.input_dir.mkdir()
    cfg.output = tmp_path / 'output'
    cfg.crop = ((0, 40), (0, 40), (0, 40))
    for mouse in ('25SSC15', '25SSC23'):
        data = np.full((40, 40, 40), -1000, np.float32)
        data[10:30, 10:30, 10:30] = 100
        source = nib.Nifti1Image(data, np.diag([.2, .2, .2, 1]))
        nib.save(source, cfg.input_dir / f'{mouse}_ct.nii.gz')
    cache = prepare_pair(cfg)
    assert len(list(cache.glob('*_body.nii.gz'))) == 2
    for mouse in json.loads((cache / 'mice.json').read_text()):
        assert nib.load(cache / f'{mouse}.nii.gz').shape == (40, 40, 40)
    assert prepare_pair(cfg) == cache


def test_grid_keeps_dark_tissue_inside_mask() -> None:
    mask = np.zeros((12, 12, 12), dtype=bool)
    mask[2:10, 2:10, 2:10] = True
    points = volume_grid(mask.shape, 2, mask)
    assert len(points) == 64
    assert mask[tuple(points.T)].all()
