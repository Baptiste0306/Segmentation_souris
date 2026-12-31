"""Tests géométriques et numériques du benchmark sans poids préentraînés."""
import json
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np

from src.benchmark_data import choose_mice, load_benchmark, grid_labels, dense_labels
from src.clustering import benchmark, fit_centers, neighbor_indices, optimize_potts, result_folder


def test_selection(tmp_path: Path) -> None:
    cfg = load_benchmark()
    cfg.input_dir = tmp_path
    for name in ("25SSC15", "25SSC21", "23S1"):
        (tmp_path / f"{name}_ct.nii.gz").touch()
    (tmp_path / "25SSC15_pet_static.nii.gz").touch()
    first = choose_mice(cfg)
    assert first[0].mouse == "25SSC15"
    assert first[1].mouse != first[0].mouse
    assert all(s.mouse.startswith('25SSC') for s in first)
    assert [s.path for s in first] == [s.path for s in choose_mice(cfg)]


def test_potts_energy_and_six_neighbors() -> None:
    xyz = np.indices((3, 3, 3)).reshape(3, -1).T * 2
    neighbors = neighbor_indices(xyz, 2)
    assert (neighbors[13] >= 0).sum() == 6
    unary = np.zeros((27, 2), np.float32)
    unary[:, 1] = 2
    unary[13] = [1, 0]
    initial = unary.argmin(1)
    result, energies = optimize_potts(unary, initial, neighbors, xyz, 2, 1., 20)
    assert result[13] == 0
    assert np.all(np.diff(energies) <= 1e-6)
    result, _ = optimize_potts(unary, initial, neighbors, xyz, 2, 0., 20)
    np.testing.assert_array_equal(result, initial)
    # Un trou dans le corps ne crée aucune connexion à travers le fond.
    holes = neighbor_indices(np.array([[0, 0, 0], [4, 0, 0]]), 2)
    assert (holes == -1).all()


def test_benchmark_resume_and_reprojection(tmp_path: Path) -> None:
    cfg = load_benchmark()
    cfg.output = tmp_path
    cfg.models, cfg.views, cfg.clusters, cfg.lambdas = ["dinov3"], ["axial"], [2], [0., 1.]
    cfg.step = 1
    cfg.kmeans_iterations = 2
    cache = cfg.run / "prepared"
    features = cfg.run / "features" / "dinov3"
    cache.mkdir(parents=True)
    features.mkdir(parents=True)
    (cache / "mice.json").write_text(json.dumps(["a", "b"]))
    xyz = np.indices((4, 4, 4)).reshape(3, -1).T
    affine = np.diag([.2, .2, .2, 1])
    rng = np.random.default_rng(42)
    for mouse in ("a", "b"):
        body = np.ones((4, 4, 4), np.uint8)
        nib.save(nib.Nifti1Image(body, affine), cache / f"{mouse}.nii.gz")
        nib.save(nib.Nifti1Image(body, affine), cache / f"{mouse}_body.nii.gz")
        np.savez(features / f"{mouse}.npz", xyz=xyz, axial=rng.normal(size=(64, 3)))
    benchmark(cfg)
    state = result_folder(cfg, "dinov3", "a", "axial", 2) / "kmeans.npz"
    modified = state.stat().st_mtime_ns
    benchmark(cfg, potts=True)
    assert state.stat().st_mtime_ns == modified
    result = nib.load(state.with_name("potts_l1_i20.nii.gz"))
    assert result.shape == (4, 4, 4)
    np.testing.assert_allclose(result.affine, affine)
    assert set(np.unique(result.dataobj)) <= {1, 2}
    with np.load(state) as saved:
        original = grid_labels(xyz, saved["labels"], (4, 4, 4), 1)
    np.testing.assert_array_equal(original, nib.load(state.with_name("potts_l0_i20.nii.gz")).dataobj)
    np.testing.assert_array_equal(dense_labels(original, (4, 4, 4), 1), original)


def test_all_embeddings_participate_each_pass(monkeypatch) -> None:
    from src import clustering
    batches = []
    estimator = SimpleNamespace(partial_fit=lambda x: batches.append(x.copy()))
    monkeypatch.setattr(clustering, 'MiniBatchKMeans', lambda *args, **kwargs: estimator)
    cfg = load_benchmark()
    cfg.kmeans_batch, cfg.kmeans_iterations = 4, 2
    x = np.arange(9, dtype=np.float32)[:, None]
    assert fit_centers(x, 3, cfg) is estimator
    # Deux lots de 4 et 5 points par passage, sans oubli ni répétition.
    assert [len(b) for b in batches] == [4, 5, 4, 5]
    for i in (0, 2):
        np.testing.assert_array_equal(np.sort(np.concatenate(batches[i:i+2])[:, 0]), x[:, 0])


def test_saved_labels_are_zero_outside_body(tmp_path: Path) -> None:
    from src.clustering import save_result
    cfg = load_benchmark()
    cfg.step = 1
    shape = (4, 4, 4)
    xyz = np.indices(shape).reshape(3, -1).T
    body = np.zeros(shape, dtype=bool)
    body[1:3, 1:3, 1:3] = True
    image = nib.Nifti1Image(np.zeros(shape, np.float32), np.eye(4))
    path = tmp_path / 'clusters.nii.gz'
    save_result(path, np.zeros(len(xyz), dtype=int), xyz, image, body, cfg)
    labels = np.asarray(nib.load(path).dataobj)
    assert not labels[~body].any()
    assert (labels[body] == 1).all()
