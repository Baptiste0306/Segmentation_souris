"""K-Means indépendant par souris et Potts 3D à six voisins."""
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import nibabel as nib
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics.pairwise import euclidean_distances

from src.benchmark_data import Benchmark, dense_labels, grid_labels


def neighbor_indices(xyz: np.ndarray, step: int) -> np.ndarray:
    """Construit les six liens. Les points séparés par un trou de grille ne sont jamais reliés."""
    origin = xyz.min(0)
    ijk = (xyz - origin) // step
    index = np.full(tuple(ijk.max(0)+1), -1, dtype=np.int32)
    index[tuple(ijk.T)] = np.arange(len(xyz))
    neighbors = np.full((len(xyz), 6), -1, np.int32)
    for axis in range(3):
        for side, delta in enumerate((-1, 1)):
            shifted = ijk.copy()
            shifted[:, axis] += delta
            valid = ((shifted >= 0) & (shifted < index.shape)).all(1)
            neighbors[valid, 2*axis+side] = index[tuple(shifted[valid].T)]
    return neighbors


def optimize_potts(unary: np.ndarray, initial: np.ndarray, neighbors: np.ndarray,
                   xyz: np.ndarray, step: int, weight: float, iterations: int) -> tuple[np.ndarray, list[float]]:
    """ICM rouge-noir. Les centroïdes restent fixes, chaque passe réduit l'énergie."""
    labels = initial.copy()
    parity = ((xyz - xyz.min(0)) // step).sum(1) % 2
    valid = neighbors >= 0
    safe = np.maximum(neighbors, 0)
    history = []

    def energy() -> float:
        different = labels[:, None] != labels[safe]
        return float(unary[np.arange(len(labels)), labels].sum() + weight * (different & valid).sum()/2)

    history.append(energy())
    for _ in range(iterations):
        changed = 0
        for color in (0, 1):
            ids = np.flatnonzero(parity == color)
            costs = unary[ids].copy()
            adjacent = labels[safe[ids]]
            for cluster in range(unary.shape[1]):
                costs[:, cluster] += weight * ((adjacent != cluster) & valid[ids]).sum(1)
            proposed = costs.argmin(1)
            old = labels[ids]
            improve = costs[np.arange(len(ids)), proposed] < costs[np.arange(len(ids)), old] - 1e-7
            labels[ids[improve]] = proposed[improve]
            changed += int(improve.sum())
        history.append(energy())
        if not changed:
            break
    return labels, history


def result_folder(cfg: Benchmark, model: str, mouse: str, view: str, k: int) -> Path:
    """Sépare les caches selon les paramètres du clustering."""
    settings = ["all_embeddings_v1", cfg.seed, cfg.kmeans_batch, cfg.kmeans_iterations]
    key = sha256(json.dumps(settings).encode()).hexdigest()[:10]
    return cfg.run / "clusters" / key / model / mouse / view / f"k{k}"


def fit_centers(x: np.ndarray, k: int, cfg: Benchmark) -> MiniBatchKMeans:
    """Parcourt tous les embeddings par petits lots, mélangés à chaque passage."""
    if len(x) < k:
        raise ValueError("Il faut au moins K embeddings.")
    batch = max(k, cfg.kmeans_batch)
    model = MiniBatchKMeans(k, batch_size=batch, random_state=cfg.seed, n_init=3)
    rng = np.random.default_rng(cfg.seed)
    for _ in range(cfg.kmeans_iterations):
        order = rng.permutation(len(x))
        for start in range(0, len(x), batch):
            stop = min(start + batch, len(x))
            # Rattache une fin de lot trop courte au lot précédent.
            if len(x) - stop < k:
                stop = len(x)
            model.partial_fit(x[order[start:stop]])
            if stop == len(x):
                break
    return model


def save_result(path: Path, labels: np.ndarray, xyz: np.ndarray,
                image: nib.Nifti1Image, body: np.ndarray, cfg: Benchmark) -> None:
    """Écrit les clusters sur le CT avec zéro hors du masque corporel."""
    grid = grid_labels(xyz, labels, image.shape, cfg.step)
    dense = dense_labels(grid, image.shape, cfg.step)
    dense[~body] = 0
    temp = path.with_name(path.name.replace(".nii.gz", ".tmp.nii.gz"))
    nib.save(nib.Nifti1Image(dense, image.affine), temp)
    temp.replace(path)


def benchmark(cfg: Benchmark, potts: bool = False) -> None:
    """Relance les calculs manquants à partir des embeddings sauvegardés."""
    cache = cfg.run / "prepared"
    mice = json.loads((cache / "mice.json").read_text())
    for name in cfg.models:
        for mouse in mice:
            image = nib.load(cache / f"{mouse}.nii.gz")
            body = np.asarray(nib.load(cache / f"{mouse}_body.nii.gz").dataobj) > 0
            with np.load(cfg.run / "features" / name / f"{mouse}.npz") as data:
                xyz = data["xyz"]
                neighbors = neighbor_indices(xyz, cfg.step) if potts else None
                for view in cfg.views:
                    x = data[view].astype(np.float32)
                    for k in cfg.clusters:
                        if k > len(x):
                            raise ValueError(f"{mouse} contient moins de {k} points.")
                        folder = result_folder(cfg, name, mouse, view, k)
                        folder.mkdir(parents=True, exist_ok=True)
                        state = folder / "kmeans.npz"
                        if not state.exists():
                            started = perf_counter()
                            km = fit_centers(x, k, cfg)
                            labels = km.predict(x)
                            temp = state.with_suffix(".tmp.npz")
                            np.savez(temp, centers=km.cluster_centers_, labels=labels,
                                     seconds=perf_counter()-started)
                            temp.replace(state)
                        with np.load(state) as saved:
                            centers, labels = saved["centers"], saved["labels"]
                        target = folder / "kmeans.nii.gz"
                        if not target.exists():
                            save_result(target, labels, xyz, image, body, cfg)
                        if not potts:
                            print(name, mouse, view, k, "K-Means prêt")
                            continue
                        # Une échelle commune rend lambda comparable entre modèles.
                        unary = euclidean_distances(x, centers, squared=True)
                        scale = max(float(np.median(unary.min(1))), 1e-8)
                        unary /= scale
                        for weight in cfg.lambdas:
                            stem = f"potts_l{weight:g}_i{cfg.potts_iterations}"
                            stamp = folder / f"{stem}.json"
                            if stamp.exists():
                                continue
                            started = perf_counter()
                            result, energy = optimize_potts(unary, labels, neighbors, xyz, cfg.step,
                                                            weight, cfg.potts_iterations)
                            save_result(folder / f"{stem}.nii.gz", result, xyz, image, body, cfg)
                            stamp.write_text(json.dumps({"lambda": weight, "unary_scale": scale,
                                                        "energy": energy, "seconds": perf_counter()-started}))
                            print(name, mouse, view, k, weight, energy[-1])
