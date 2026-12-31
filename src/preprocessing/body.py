"""Masque du corps pour écarter le support, sans modèle de segmentation."""
from collections.abc import Callable
import numpy as np
from pydantic import Field
from scipy import ndimage as ndi

from src.config import Settings


class BodyMaskConfig(Settings):
    threshold: float
    erosion_iterations: int = Field(ge=1)
    reconstruction_neighbors: int = Field(default=2, ge=1, le=6)
    stationary_fraction: float = Field(gt=0, le=1)


def largest_component(mask: np.ndarray) -> np.ndarray:
    """Conserve une seule composante 3D à six voisins, celle de volume maximal."""
    labels, count = ndi.label(mask)
    if not count:
        raise ValueError("Aucun corps détecté. Vérifier les réglages body_mask et le CT.")
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == sizes.argmax()


def reconstruct_neighbors(marker: np.ndarray, allowed: np.ndarray, minimum: int) -> np.ndarray:
    """Ajoute simultanément les voxels ayant minimum voisins directs déjà inclus."""
    if marker.shape != allowed.shape or np.any(marker & ~allowed):
        raise ValueError('Le germe doit être inclus dans le masque autorisé, sur la même grille.')
    if not 1 <= minimum <= 6:
        raise ValueError('Le nombre de voisins doit être compris entre 1 et 6.')
    if minimum == 1:
        return ndi.binary_propagation(marker, mask=allowed)
    if not marker.any():
        return marker.copy()

    # Avec >= 2 voisins directs, la croissance ne peut dépasser la boîte du germe.
    # Ce cadrage accélère le calcul sans changer la règle ni le résultat.
    bounds = body_bounds(marker, margin=0)
    box = tuple(slice(a, b) for a, b in bounds)
    grown, domain = marker[box].copy(), allowed[box]
    kernel = ndi.generate_binary_structure(3, 1).astype(np.uint8)
    kernel[1,1,1] = 0
    counts = ndi.convolve(grown.astype(np.uint8), kernel, mode='constant', cval=0)
    while True:
        added = domain & ~grown & (counts >= minimum)
        if not added.any():
            break
        grown[added] = True
        for axis in range(3):
            low, high = [slice(None)]*3, [slice(None)]*3
            low[axis], high[axis] = slice(None, -1), slice(1, None)
            counts[tuple(low)] += added[tuple(high)]
            counts[tuple(high)] += added[tuple(low)]
    result = np.zeros_like(marker)
    result[box] = grown
    return result


def body_mask(data: np.ndarray, cfg: BodyMaskConfig,
              on_stage: Callable[[str, np.ndarray], None] | None = None) -> np.ndarray:
    """Seuil, retrait du berceau, érosion, reconstruction et remplissage axial."""
    candidate = data > cfg.threshold
    if on_stage:
        on_stage('Seuil', candidate)
    stationary = candidate.mean(axis=2) > cfg.stationary_fraction
    stationary = ndi.binary_dilation(stationary, iterations=1)
    candidate &= ~stationary[:, :, None]
    if on_stage:
        on_stage('Retrait du berceau', candidate)
    eroded = ndi.binary_erosion(candidate, iterations=cfg.erosion_iterations)
    if on_stage:
        on_stage('Érosion', eroded)
    marker = largest_component(eroded)
    if on_stage:
        on_stage('Germe principal érodé', marker)
    mask = reconstruct_neighbors(marker, candidate, cfg.reconstruction_neighbors)
    if on_stage:
        on_stage('Reconstruction par connexité', mask)
    for z in range(mask.shape[2]):
        mask[:, :, z] = ndi.binary_fill_holes(mask[:, :, z])
    if on_stage:
        on_stage('Remplissage des trous', mask)
    return mask


def body_bounds(mask: np.ndarray, margin: int = 3) -> tuple[tuple[int, int], ...]:
    """Boîte englobante du corps, avec une petite marge exprimée en voxels."""
    xyz = np.argwhere(mask)
    if not len(xyz):
        raise ValueError("Masque corporel vide.")
    low = np.maximum(0, xyz.min(0) - margin)
    high = np.minimum(mask.shape, xyz.max(0) + 1 + margin)
    return tuple((int(a), int(b)) for a, b in zip(low, high))
