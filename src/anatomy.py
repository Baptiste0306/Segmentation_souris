"""Nettoyage des masques d'organes pour le parcours AutoMICE."""
import numpy as np
from scipy import ndimage as ndi

from src.study import ORGANS, Study


def ball(radius: float) -> np.ndarray:
    n = int(np.ceil(radius))
    xyz = np.ogrid[-n:n+1, -n:n+1, -n:n+1]
    return sum(axis**2 for axis in xyz) <= radius**2 + 1e-8


def clean_masks(labels: np.ndarray, cfg: Study) -> dict[str, np.ndarray]:
    opened = np.zeros_like(labels)
    eroded = np.zeros_like(labels)
    kernel = ball(cfg.opening_mm / cfg.spacing_mm)
    inner = ball(cfg.erosion_mm / cfg.spacing_mm)
    for i, organ in enumerate(ORGANS[1:], 1):
        components, _ = ndi.label(ndi.binary_opening(labels == i, structure=kernel))
        keep = np.bincount(components.ravel()) * cfg.spacing_mm**3 >= cfg.min_mm3[organ]
        keep[0] = False
        mask = keep[components]
        opened[mask] = i
        eroded[ndi.binary_erosion(mask, structure=inner)] = i
    return {"opened": opened, "eroded": eroded, "border": opened - eroded}
