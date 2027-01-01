"""Moyennes sphériques et distance cosinus minimale par rayon."""
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch.nn import functional as F

from src.anatomical_anomaly import Anomaly, save_arrays
from src.registration import Registration


def pool(features: torch.Tensor, mm: np.ndarray, centers: np.ndarray, radius: int) -> torch.Tensor:
    """Moyenne des vecteurs bruts, fond inclus, puis normalisation pour le cosinus."""
    if radius == 0:
        pooled = features[torch.as_tensor(centers, device=features.device)]
    else:
        neighbors = cKDTree(mm[centers]).sparse_distance_matrix(
            cKDTree(mm), radius + 1e-6, output_type="coo_matrix").tocsr()
        indices = torch.as_tensor(neighbors.indices, device=features.device, dtype=torch.long)
        offsets = torch.as_tensor(neighbors.indptr[:-1], device=features.device, dtype=torch.long)
        pooled = F.embedding_bag(indices, features, offsets, mode="mean")
    if (pooled.norm(dim=1) == 0).any():
        raise ValueError("Distance cosinus indéfinie pour un embedding nul.")
    return F.normalize(pooled, dim=1)


def distances(query: torch.Tensor, reference: torch.Tensor, xyz: np.ndarray, healthy_xyz: np.ndarray,
              spacing: float, radii: list, batch: int) -> dict:
    """Réutilise le produit scalaire de chaque bloc pour tous les rayons."""
    points = torch.as_tensor(xyz, device=query.device, dtype=torch.float32)
    healthy = torch.as_tensor(healthy_xyz, device=query.device, dtype=torch.float32)
    local = sorted((r for r in radii if r != "global"), reverse=True)
    scores = {r: torch.empty(len(query), device=query.device) for r in radii}
    for start in range(0, len(query), batch):
        rows = slice(start, start + batch)
        similarity = query[rows] @ reference.T
        if "global" in scores:
            scores["global"][rows] = similarity.amax(dim=1)
        if local:
            # Distances directes en indices, pour distinguer exactement le rayon zéro.
            separation = torch.cdist(points[rows], healthy, compute_mode="donot_use_mm_for_euclid_dist")
            for radius in local:
                similarity.masked_fill_(separation > radius / spacing + 1e-5, -torch.inf)
                scores[radius][rows] = similarity.amax(dim=1)
    result = {}
    for radius, values in scores.items():
        values[values == -torch.inf] = torch.nan
        result[radius] = (1 - values.clamp(-1, 1)).cpu().numpy()
    return result


def score_file(study: Anomaly, mouse: str, model: str, radius: int) -> Path:
    return study.root / mouse / f"{model}_pool{radius}.npz"


def read_features(folder: Path, model: str, device: str) -> tuple:
    with np.load(folder / "grid.npz") as grid, np.load(folder / f"{model}.npz") as data:
        features = torch.as_tensor(data["multi"], device=device, dtype=torch.float32)
        return features, grid["xyz"], grid["centers"]


@torch.inference_mode()
def score_anatomy(cfg: Registration, study: Anomaly) -> None:
    """Compare chaque mobile à la seule référence saine et reprend par carte."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for model in study.benchmark.models:
        healthy = {}
        for mouse in cfg.scans:
            if mouse == cfg.reference:
                continue
            mobile = None
            for radius in study.pooling_mm:
                path = score_file(study, mouse, model, radius)
                saved = {}
                if path.exists():
                    with np.load(path) as data:
                        saved = dict(data)
                missing = [r for r in study.search_mm if str(r) not in saved]
                if not missing:
                    continue
                print(mouse, model, radius, "mm", flush=True)
                if not healthy:
                    ref, positions, valid = read_features(study.root / cfg.reference, model, device)
                    healthy_xyz = positions[valid]
                    for scale in study.pooling_mm:
                        healthy[scale] = pool(ref, positions * cfg.spacing_mm, valid, scale)
                    del ref
                if mobile is None:
                    mobile, xyz, centers = read_features(study.root / mouse, model, device)
                query = pool(mobile, xyz * cfg.spacing_mm, centers, radius)
                scores = distances(query, healthy[radius], xyz[centers], healthy_xyz,
                                   cfg.spacing_mm, missing, study.batch_points)
                saved.update({str(r): values for r, values in scores.items()})
                saved["xyz"] = xyz[centers]
                save_arrays(path, **saved)
