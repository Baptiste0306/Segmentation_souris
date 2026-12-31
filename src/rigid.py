"""Recalage rigide mobile → référence en coordonnées physiques RAS (mm)."""
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial.transform import Rotation

from src.study import ORGANS


def rigid_matrix(params: np.ndarray, center: np.ndarray) -> np.ndarray:
    """Applique les rotations XYZ autour du centre mobile, puis la translation."""
    matrix = np.eye(4)
    rotation = Rotation.from_euler("xyz", params[3:], degrees=True).as_matrix()
    matrix[:3, :3] = rotation
    matrix[:3, 3] = center + params[:3] - rotation @ center
    return matrix


def project(data: np.ndarray, affine: np.ndarray, grid: tuple, transform: np.ndarray,
            *, ct: bool = False) -> np.ndarray:
    """Échantillonne la source sur la grille cible, au plus proche pour les labels."""
    shape, target = grid
    inverse = np.linalg.solve(transform @ affine, target)
    return ndi.affine_transform(data, inverse, output_shape=shape, order=int(ct),
                                cval=-1000 if ct else 0, output=np.float32 if ct else np.uint8)


def organ_masks(labels: np.ndarray) -> dict[str, tuple]:
    """Limite les calculs aux boîtes des organes et conserve leurs origines XYZ."""
    masks = {}
    for label, box in enumerate(ndi.find_objects(labels, max_label=7), 1):
        if box is not None:
            mask = (labels[box] == label).astype(np.uint8)
            origin = np.array([s.start for s in box])
            masks[ORGANS[label]] = (mask, origin, int(mask.sum()))
    return masks


def dice(fixed: tuple | None, moving: tuple | None, voxel_map: np.ndarray) -> float | None:
    """Dice binaire sur la grille fixe étendue pour compter les voxels hors champ."""
    if fixed is None or moving is None:
        return None
    ref, start, count = fixed
    src, offset, _ = moving
    rotation = voxel_map[:3, :3]
    shift = rotation @ offset + voxel_map[:3, 3] - start
    # Boîte englobante après rotation, avec une marge pour le plus proche voisin.
    extent = rotation * np.array(src.shape)
    low = np.floor(shift + extent.clip(max=0).sum(axis=1)).astype(int) - 2
    high = np.ceil(shift + extent.clip(min=0).sum(axis=1)).astype(int) + 2
    left, right = np.maximum(0, low), np.minimum(ref.shape, high)
    if np.any(left >= right):
        return 0.0
    inv = np.linalg.inv(rotation)
    warped = ndi.affine_transform(src, inv, inv @ (low - shift), output_shape=tuple(high - low),
                                  order=0, mode="grid-constant")
    a = tuple(map(slice, left, right))
    b = tuple(map(slice, left - low, right - low))
    overlap = np.count_nonzero(ref[a] & warped[b])
    return 2 * overlap / (count + np.count_nonzero(warped))


def register(fixed: dict, moving: dict, affine: np.ndarray, weights: dict[str, float],
             steps: list, max_sweeps: int) -> dict:
    """Maximise le Dice pondéré par recherche locale sur les six paramètres."""
    names = [name for name, weight in weights.items() if weight > 0]
    missing = set(names) - (fixed.keys() & moving.keys())
    if missing:
        raise ValueError(f"Organes requis absents : {sorted(missing)}")
    w = np.array([weights[name] for name in names])
    inverse = np.linalg.inv(affine)

    def center(masks: dict) -> np.ndarray:
        points = [masks[n][1] + ndi.center_of_mass(masks[n][0]) for n in names]
        return affine[:3, :3] @ np.average(points, axis=0, weights=w) + affine[:3, 3]

    pivot = center(moving)

    def scores(params: np.ndarray, organs: list) -> dict:
        mapping = inverse @ rigid_matrix(params, pivot) @ affine
        return {n: dice(fixed.get(n), moving.get(n), mapping) for n in organs}

    def objective(params: np.ndarray) -> float:
        return float(np.average(list(scores(params, names).values()), weights=w))

    zero = np.zeros(6)
    aligned = np.r_[center(fixed) - pivot, np.zeros(3)]
    params = max((aligned, zero), key=objective)
    best = objective(params)
    for mm, degrees in steps:
        for _ in range(max_sweeps):
            previous = best
            for delta in np.diag([mm] * 3 + [degrees] * 3):
                for trial in (params + delta, params - delta):
                    value = objective(trial)
                    if value > best:
                        params, best = trial, value
            if best == previous:
                break
    return dict(matrix=rigid_matrix(params, pivot).tolist(), center_mm=pivot.tolist(),
                translation_mm=params[:3].tolist(), rotation_deg=params[3:].tolist(),
                before=scores(zero, ORGANS[1:]), after=scores(params, ORGANS[1:]),
                objective_before=objective(zero), objective_after=best)
