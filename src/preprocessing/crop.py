"""Crop commun en indices RAS et masque corporel, sans padding."""
import json
from pathlib import Path

import nibabel as nib
from nibabel.processing import resample_to_output
import numpy as np
from pydantic import BaseModel, ConfigDict
from src.preprocessing.body import BodyMaskConfig, body_mask, body_bounds


class ScanSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mouse: str
    group: str
    path: Path


def crop_image(image: nib.Nifti1Image,
               bounds: tuple[tuple[int, int], tuple[int, int], tuple[int, int]]) -> nib.Nifti1Image:
    """Applique les mêmes trois slices et conserve les coordonnées physiques."""
    if len(bounds) != 3 or any(a < 0 or b <= a or b > n for (a, b), n in zip(bounds, image.shape)):
        raise ValueError("Les bornes du crop doivent rester dans le volume rééchantillonné.")
    return image.slicer[tuple(slice(a, b) for a, b in bounds)]


def resample_ct(path: Path, spacing_mm: float) -> nib.Nifti1Image:
    """Place le CT complet sur la grille RAS isotrope du masque corporel."""
    image = nib.load(path)
    if len(image.shape) != 3:
        raise ValueError("Un CT scalaire 3D est attendu.")
    source = nib.Nifti1Image(image.get_fdata(dtype=np.float32), image.affine)
    return resample_to_output(source, voxel_sizes=(spacing_mm,)*3, order=1, cval=-1000)


def prepare_scan(scan: ScanSpec, cache: Path, spacing_mm: float,
                 bounds: tuple[tuple[int, int], tuple[int, int], tuple[int, int]] | None,
                 mask_cfg: BodyMaskConfig) -> None:
    """Calcule le masque avant le crop pour distinguer le corps du support."""
    image = nib.load(scan.path)
    resampled = resample_ct(scan.path, spacing_mm)
    mask = body_mask(resampled.get_fdata(dtype=np.float32), mask_cfg)
    if bounds is None:
        bounds = body_bounds(mask)
    cropped = crop_image(resampled, bounds)
    mask_image = crop_image(nib.Nifti1Image(mask.astype(np.uint8), resampled.affine), bounds)
    if not np.asarray(mask_image.dataobj).any():
        raise ValueError(f"Le crop de {scan.mouse} ne contient aucun corps détecté.")
    if np.asarray(mask_image.dataobj).sum() != mask.sum():
        raise ValueError(f"Le crop coupe le masque de {scan.mouse}. Agrandir les bornes communes.")
    metadata = dict(mouse=scan.mouse, group=scan.group, path=str(scan.path),
                    source_shape=list(image.shape), source_affine=image.affine.tolist(),
                    affine=cropped.affine.tolist(), shape=list(cropped.shape),
                    spacing_mm=spacing_mm, crop=bounds, resampled_shape=list(resampled.shape),
                    body_mask=mask_cfg.model_dump(), body_voxels=int(mask.sum()))
    cache.mkdir(parents=True, exist_ok=True)
    nib.save(cropped, cache / f'{scan.mouse}.nii.gz')
    nib.save(mask_image, cache / f'{scan.mouse}_body.nii.gz')
    (cache / f'{scan.mouse}.json').write_text(json.dumps(metadata), encoding='utf-8')
