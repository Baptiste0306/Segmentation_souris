import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import torch

from src.anomaly import calibrate, detect, fit_centers, project_scores, sample_train, thresholds
from src.cohort import list_test_scans, select_pairs
from src.config import load_config
from src.embeddings import LEVELS, crop_volume, merge_windows, token_affine
from src.preprocessing.volumes import PreparedVolume


def test_only_ct_23(tmp_path: Path) -> None:
    for name in ("23S1_FDG_pet_static.nii.gz", "22S1_ct.nii", "23S1_ct.json"):
        (tmp_path / name).touch()
    with pytest.raises(ValueError):
        list_test_scans(tmp_path)
    scan = tmp_path / "23S1_FDG_ct.nii.gz"
    scan.touch()
    assert list_test_scans(tmp_path) == [scan]


class Probe(torch.nn.Module):
    def forward(self, image: torch.Tensor, normalize: bool) -> list[torch.Tensor]:
        assert not normalize
        return [image[:, :, ::s, ::s, ::s].expand(-1, c, -1, -1, -1)
                for c, s in LEVELS.items()]


@pytest.mark.parametrize("overlap", [0.25, 0.5])
def test_window_alignment(overlap: float) -> None:
    image = torch.arange(137.).reshape(1, 137, 1, 1).expand(1, 137, 17, 15)
    grids = merge_windows(image, Probe(), "cpu", overlap)
    for c, s in LEVELS.items():
        expected = image[0, ::s, ::s, ::s].numpy()
        assert grids[c].shape == (*expected.shape, c)
        assert grids[c].dtype == np.float16
        np.testing.assert_array_equal(grids[c][..., -1], expected)


def test_crop_and_reprojection() -> None:
    affine = np.diag([-0.2, 0.2, 0.4, 1.])
    affine[:3, 3] = [12, 4, -7]
    original = nib.Nifti1Image(np.zeros((12, 10, 8)), affine)
    volume = PreparedVolume(original, torch.zeros(1, *original.shape), affine, {})
    bounds = ((2, 10), (2, 8), (0, 8))
    image, shifted = crop_volume(volume, bounds)
    assert image.shape == (1, 8, 6, 8)
    grid = token_affine(shifted, 2)
    np.testing.assert_allclose(grid[:, 3], affine @ [2.5, 2.5, 0.5, 1])
    scores = np.indices((4, 3, 4))[0].astype(float) + 1
    result = project_scores(scores, grid, original, bounds)
    np.testing.assert_allclose(result.affine, affine)
    np.testing.assert_allclose(result.get_fdata()[:, 4, 4], [0, 0, 1, 1.25, 1.75, 2.25, 2.75, 3.25, 3.75, 4, 0, 0])


def test_pairs_and_fallback() -> None:
    names = [f"data/M{i:02d}_{t}h/CT140.{ext}" for i in range(20)
             for t in ("002", "0.25") for ext in ("img", "hdr")]
    assert len(select_pairs(names)) == 20
    with pytest.raises(ValueError):
        select_pairs(names[4:])
    cfg = load_config().anomaly.model_copy(update={"min_count": 2})
    q, backup, counts = thresholds(np.array([0, 0, 1]), np.array([1., 2., 10.]), 3, cfg)
    np.testing.assert_array_equal(counts, [2, 1, 0])
    np.testing.assert_allclose(q, [1.99, backup, backup])


def test_clustering_to_scores(tmp_path: Path) -> None:
    cfg = load_config().anomaly.model_copy(update={"samples_per_mouse": 12, "min_count": 3})
    rng = np.random.default_rng(42)
    folders = [tmp_path / str(i) for i in range(4)]
    for i, folder in enumerate(folders):
        folder.mkdir()
        grid = rng.normal([0, 8, 0, 50][i], 0.2, (4, 4, 4, 36))
        np.save(folder / "36.npy", grid.astype(np.float16))
    samples = sample_train(folders[:2], 36, cfg)
    assert samples.shape == (24, 36)
    assert (samples[:, 0] > 4).sum() == 12
    centers, loss = fit_centers(samples, 2, cfg)
    assert loss > 0
    np.savez(tmp_path / "36-2.npz", centers=centers)
    grids = {"validation": [folders[2]], "test": [folders[3]]}
    calibration = calibrate(grids, tmp_path, 36, 2, cfg)
    scan = tmp_path / "23_ct.nii"
    nib.save(nib.Nifti1Image(np.zeros((4, 4, 4)), np.eye(4)), scan)
    metadata = {"grids": {"36": {"affine": np.eye(4).tolist()}}, "crop": [[0, 4]] * 3}
    (folders[3] / "metadata.json").write_text(json.dumps(metadata))
    outputs = detect({"test": [scan]}, grids, calibration, cfg)
    assert np.all(nib.load(outputs[scan]).get_fdata() > 1)
