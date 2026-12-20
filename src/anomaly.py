"""Apprentissage sur train, calibration sur validation et scores continus sur test."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy.ndimage import affine_transform
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import pairwise_distances_argmin_min
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm

from src.cohort import Cohort
from src.config import AnomalyConfig
from src.embeddings import LEVELS, fingerprint
from src.preprocessing.volumes import load_volume


def read_grid(folder: Path, level: int) -> np.ndarray:
    return np.load(folder / f"{level}.npy", mmap_mode="r")


def sample_train(paths: list[Path], level: int, cfg: AnomalyConfig) -> np.ndarray:
    """Même quota sans remise, limité par la plus petite grille."""
    rng = np.random.default_rng(cfg.seed)
    grids = [read_grid(p, level).reshape(-1, level) for p in paths]
    quota = min(cfg.samples_per_mouse, min(map(len, grids)))
    samples = np.empty((len(paths), quota, level), dtype=np.float32)
    for target, grid in zip(samples, grids):
        indices = rng.choice(len(grid), quota, replace=False)
        target[:] = grid[np.sort(indices)]
    return samples.reshape(-1, level)


def fit_centers(samples: np.ndarray, k: int, cfg: AnomalyConfig) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(cfg.seed)
    model = MiniBatchKMeans(n_clusters=k, random_state=cfg.seed, batch_size=cfg.batch_size,
                            n_init=1, compute_labels=False)
    for _ in range(cfg.epochs):
        order = rng.permutation(len(samples))
        for i in range(0, len(samples), cfg.batch_size):
            model.partial_fit(samples[order[i:i + cfg.batch_size]])
    return model.cluster_centers_, -model.score(samples)


def benchmark_kmeans(grids: Cohort, cfg: AnomalyConfig) -> Path:
    key = fingerprint(grids["train"], cfg.seed, cfg.samples_per_mouse, cfg.batch_size, cfg.epochs)
    folder = cfg.output_dir / "kmeans" / key
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "split.json").write_text(json.dumps({g: [p.name for p in grids[g]]
                                                 for g in ("train", "validation")}, indent=2))
    fig, axes = plt.subplots(1, len(LEVELS), figsize=(17, 3.5))
    for level, axis in zip(LEVELS, axes):
        samples = None
        inertia = []
        for k in tqdm(cfg.clusters, desc=f"{level} canaux"):
            path = folder / f"{level}-{k}.npz"
            if not path.exists():
                if samples is None:
                    samples = sample_train(grids["train"], level, cfg)
                with threadpool_limits(limits=2):
                    centers, loss = fit_centers(samples, k, cfg)
                temp = path.with_suffix(".tmp.npz")
                np.savez(temp, centers=centers, inertia=loss, count=len(samples))
                temp.replace(path)
            with np.load(path) as result:
                inertia.append(float(result["inertia"]))
        axis.plot(cfg.clusters, inertia, "o-")
        axis.set(title=f"{level} canaux", xlabel="K", ylabel="Inertie train")
    fig.tight_layout()
    fig.savefig(folder / "inertia.png")
    plt.show()
    return folder


def nearest(grid: np.ndarray, centers: np.ndarray, batch: int) -> tuple[np.ndarray, np.ndarray]:
    """Distance euclidienne par blocs, sans matrice complète tokens × K."""
    rows = grid.reshape(-1, len(centers[0]))
    labels = np.empty(len(rows), dtype=np.int32)
    distances = np.empty(len(rows), dtype=np.float32)
    with threadpool_limits(limits=2):
        for i in range(0, len(rows), batch):
            region = slice(i, i + batch)
            labels[region], distances[region] = pairwise_distances_argmin_min(
                rows[region].astype(np.float32), centers)
    return labels, distances


def thresholds(labels: np.ndarray, distances: np.ndarray, k: int,
               cfg: AnomalyConfig) -> tuple[np.ndarray, float, np.ndarray]:
    global_q = float(np.quantile(distances, cfg.quantile))
    if global_q <= 0 or not np.isfinite(global_q):
        raise ValueError("Quantile global nul ou invalide.")
    counts = np.bincount(labels, minlength=k)
    values = np.full(k, global_q)
    for cluster in np.flatnonzero(counts >= cfg.min_count):
        local = np.quantile(distances[labels == cluster], cfg.quantile)
        if local > 0:
            values[cluster] = local
    return values, global_q, counts


def calibrate(grids: Cohort, folder: Path, level: int, k: int, cfg: AnomalyConfig) -> Path:
    key = fingerprint(grids["validation"], cfg.quantile, cfg.min_count)
    path = folder / f"validation-{level}-{k}-{key}.npz"
    if path.exists():
        return path
    with np.load(folder / f"{level}-{k}.npz") as model:
        centers = model["centers"]
    pairs = [nearest(read_grid(p, level), centers, cfg.batch_size) for p in grids["validation"]]
    labels, distances = (np.concatenate(items) for items in zip(*pairs))
    values, global_q, counts = thresholds(labels, distances, k, cfg)
    temp = path.with_suffix(".tmp.npz")
    np.savez(temp, centers=centers, thresholds=values, global_q=global_q, counts=counts,
             quantile=cfg.quantile, min_count=cfg.min_count)
    return temp.replace(path)


def project_scores(scores: np.ndarray, affine: np.ndarray, original: nib.Nifti1Image,
                   crop: list[list[int]]) -> nib.Nifti1Image:
    """Interpolation linéaire aux centres des voxels, zéro hors crop."""
    region = tuple(slice(lo, hi) for lo, hi in crop)
    result = np.zeros(original.shape, np.float32)
    shift = np.eye(4)
    shift[:3, 3] = np.array(crop)[:, 0]
    transform = np.linalg.solve(affine, original.affine @ shift)
    affine_transform(scores, transform, output=result[region], output_shape=result[region].shape,
                     order=1, mode="nearest")
    header = original.header.copy()
    header.set_data_dtype(np.float32)
    return nib.Nifti1Image(result, original.affine, header)


def detect(cohort: Cohort, grids: Cohort, calibration: Path, cfg: AnomalyConfig) -> dict[Path, Path]:
    with np.load(calibration) as data:
        centers, limits = data["centers"], data["thresholds"]
    level = centers.shape[1]
    folder = calibration.with_suffix("")
    folder.mkdir(exist_ok=True)
    outputs = {}
    for scan, grid_dir in zip(tqdm(cohort["test"]), grids["test"], strict=True):
        path = folder / f"{grid_dir.name}-scores.nii.gz"
        outputs[scan] = path
        if path.exists():
            continue
        metadata = json.loads((grid_dir / "metadata.json").read_text())
        grid = read_grid(grid_dir, level)
        labels, distances = nearest(grid, centers, cfg.batch_size)
        scores = (distances / limits[labels]).reshape(grid.shape[:3])
        affine = np.array(metadata["grids"][str(level)]["affine"])
        volume = project_scores(scores, affine, load_volume(scan), metadata["crop"])
        temp = folder / "partial.nii.gz"
        nib.save(volume, temp)
        temp.replace(path)
    return outputs
