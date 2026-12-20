"""Comparaisons équilibrées dans l'espace complet, sans projection PCA."""
import csv
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from src.study import MASKS, ORGANS, Study

Groups = dict[tuple[str, str], np.ndarray]
DISTANCES = ("euclidean", "cosine", "standardized")


def sample_groups(cfg: Study, mask: str) -> tuple[Groups, dict[str, str], list[dict]]:
    """Échantillonnage sans remise, effectif commun aux strates admissibles."""
    a = cfg.analysis
    mice = json.loads((cfg.run / "mice.json").read_text())
    indices, scanners, counts = {}, {}, []
    for mouse in mice:
        with np.load(cfg.run / f"{mouse}.npz") as data:
            scanners[mouse] = str(data["scanner"])
            labels = data["opened" if mask == "body" else mask]
            strata = {"body": np.arange(len(labels))} if mask == "body" else {
                name: np.flatnonzero(labels == i) for i, name in enumerate(ORGANS[1:], 1)}
            for organ, ids in strata.items():
                counts.append(dict(mouse=mouse, mask=mask, organ=organ, available=len(ids)))
                if len(ids) >= a.minimum:
                    indices[mouse, organ] = ids
    n = min([a.samples] + [len(ids) for ids in indices.values()])
    for row in counts:
        row["used"] = n if row["available"] >= a.minimum else 0
    groups = {}
    rng = np.random.default_rng(a.seed)
    for mouse in mice:
        with np.load(cfg.run / f"{mouse}.npz") as data:
            matrix = data[a.view]
            for key, ids in indices.items():
                if key[0] == mouse:
                    groups[key] = matrix[rng.choice(ids, n, replace=False)].astype(np.float32)
    return groups, scanners, counts


def distance(x: np.ndarray, center: np.ndarray, metric: str, scale: np.ndarray) -> np.ndarray:
    if metric == "cosine":
        norm = np.linalg.norm(x.astype(np.float64, copy=False), axis=-1) * np.linalg.norm(center)
        if np.any(norm == 0):
            raise ValueError("Distance cosinus indéfinie pour un vecteur nul.")
        return np.maximum(0, 1 - (x * center).sum(axis=-1) / norm)
    delta = x - center
    if metric == "standardized":
        delta /= scale
    return np.linalg.norm(delta, axis=-1)


def compare(groups: Groups, scanners: dict[str, str], mask: str) -> list[dict]:
    if len(groups) < 2:
        return []
    pooled = np.concatenate(list(groups.values()))
    scale = pooled.std(axis=0, dtype=np.float64)
    scale[scale == 0] = 1
    del pooled
    rows = []
    for metric in DISTANCES:
        stats = {}
        for key, x in groups.items():
            center = x.mean(axis=0, dtype=np.float64)
            stats[key] = center, distance(x, center, metric, scale).mean()
        for left, right in combinations(groups, 2):
            m, o = left
            p, q = right
            if m != p and o != q:
                continue
            relation = "same_mouse" if m == p else "intra" if scanners[m] == scanners[p] else "inter"
            c1, d1 = stats[left]
            c2, d2 = stats[right]
            separation = float(distance(c1, c2, metric, scale))
            dispersion = (d1 + d2) / 2
            rows.append(dict(mask=mask, metric=metric, relation=relation, mouse1=m, mouse2=p,
                             scanner1=scanners[m], scanner2=scanners[p], organ1=o, organ2=q,
                             n=len(groups[left]), separation=separation, dispersion=dispersion,
                             ratio=separation / dispersion if dispersion > 0 else np.nan))
    return rows


def global_groups(groups: Groups, mice: list[str]) -> Groups:
    common = sorted(o for m, o in groups if m == mice[0] and all((p, o) in groups for p in mice))
    if not common:
        raise ValueError("Aucun organe commun. Vérifier les masques ou réduire le pas de grille.")
    return {(m, "organs"): np.concatenate([groups[m, o] for o in common]) for m in mice}


def save_table(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(cfg: Study) -> list[dict]:
    rows, counts = [], []
    for mask in ("body", *MASKS):
        groups, scanners, available = sample_groups(cfg, mask)
        counts.extend(available)
        rows.extend(compare(groups, scanners, mask))
        if mask == "opened":
            rows.extend(compare(global_groups(groups, list(scanners)), scanners, mask))
        del groups
    save_table(cfg.run / f"counts_{cfg.analysis.view}.csv", counts)
    if not rows:
        raise ValueError("Aucune comparaison possible.")
    save_table(cfg.run / f"ratios_{cfg.analysis.view}.csv", rows)
    (cfg.run / f"analysis_{cfg.analysis.view}.json").write_text(cfg.analysis.model_dump_json(indent=2))
    print(cfg.run, len(rows), "comparaisons. Strates insuffisantes :", sum(r["used"] == 0 for r in counts))
    return rows
