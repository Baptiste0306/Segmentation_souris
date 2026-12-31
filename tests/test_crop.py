"""Le crop et la grille conservent les zones sombres sans masque corporel."""
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from src.benchmark_data import load_benchmark, prepare_pair
from src.dino import volume_grid
from src.preprocessing.crop import crop_image


def test_common_crop_padding_and_affine() -> None:
    affine = np.diag([.2, .2, .2, 1])
    for shape in ((4, 6, 8), (8, 8, 8)):
        data = np.ones(shape, dtype=np.float32)
        data[1, 1, 1] = -1000
        image = crop_image(nib.Nifti1Image(data, affine), (2, 2, 2))
        offset = (np.array(image.shape)-shape)//2
        assert image.shape == (10, 10, 10)
        np.testing.assert_allclose(nib.affines.apply_affine(image.affine, offset), [0, 0, 0], atol=1e-6)
        slices = tuple(slice(int(o), int(o+n)) for o, n in zip(offset, shape))
        np.testing.assert_array_equal(np.asarray(image.dataobj)[slices], data)


def test_common_crop_trims_larger_volume() -> None:
    affine = np.diag([.2, .2, .2, 1])
    data = np.arange(1000, dtype=np.float32).reshape(10, 10, 10)
    image = crop_image(nib.Nifti1Image(data, affine), (.8, .8, .8))
    np.testing.assert_allclose(image.affine[:3, 3], [.6, .6, .6])
    np.testing.assert_array_equal(image.dataobj, data[3:7, 3:7, 3:7])


def test_full_grid_includes_air() -> None:
    shape = (12, 12, 12)
    xyz = volume_grid(shape, 2)
    assert xyz.shape == (216, 3)
    volume = np.full(shape, -1000, dtype=np.float32)
    volume[4:8, 4:8, 4:8] = 100
    assert (volume[tuple(xyz.T)] == -1000).any()
    assert (volume[tuple(xyz.T)] == 100).any()


def test_prepare_without_body_files(tmp_path: Path) -> None:
    cfg = load_benchmark()
    cfg.input_dir = tmp_path / 'input'
    cfg.input_dir.mkdir()
    cfg.output = tmp_path / 'output'
    cfg.crop_mm = (2, 2, 2)
    for mouse in ('25SSC15', '25SSC23'):
        source = nib.Nifti1Image(np.full((8, 8, 8), -1000, np.float32), np.diag([.2, .2, .2, 1]))
        nib.save(source, cfg.input_dir / f'{mouse}_ct.nii.gz')
    cache = prepare_pair(cfg)
    assert not list(cache.glob('*_body*'))
    for mouse in json.loads((cache / 'mice.json').read_text()):
        assert nib.load(cache / f'{mouse}.nii.gz').shape == (10, 10, 10)
    assert prepare_pair(cfg) == cache
