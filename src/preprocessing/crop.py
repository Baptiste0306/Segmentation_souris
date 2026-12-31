"""Crop commun en indices RAS, sans masque ni padding."""
import json
from pathlib import Path

import nibabel as nib
from nibabel.processing import resample_to_output
import numpy as np
from pydantic import BaseModel, ConfigDict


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


def prepare_scan(scan: ScanSpec, cache: Path, spacing_mm: float,
                 bounds: tuple[tuple[int, int], tuple[int, int], tuple[int, int]]) -> None:
    """Rééchantillonne en RAS et sauvegarde le crop avec son affine."""
    image = nib.load(scan.path)
    if len(image.shape) != 3:
        raise ValueError("Un CT scalaire 3D est attendu.")
    source = nib.Nifti1Image(image.get_fdata(dtype=np.float32), image.affine)
    resampled = resample_to_output(source, voxel_sizes=(spacing_mm,)*3, order=1, cval=-1000)
    cropped = crop_image(resampled, bounds)
    metadata = dict(mouse=scan.mouse, group=scan.group, path=str(scan.path),
                    source_shape=list(image.shape), source_affine=image.affine.tolist(),
                    affine=cropped.affine.tolist(), shape=list(cropped.shape),
                    spacing_mm=spacing_mm, crop=bounds, resampled_shape=list(resampled.shape))
    cache.mkdir(parents=True, exist_ok=True)
    nib.save(cropped, cache / f'{scan.mouse}.nii.gz')
    (cache / f'{scan.mouse}.json').write_text(json.dumps(metadata), encoding='utf-8')
