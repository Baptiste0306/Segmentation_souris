"""Crop physique commun, sans masque ni filtrage d'intensité."""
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


def crop_image(image: nib.Nifti1Image, size_mm: tuple[float, float, float]) -> nib.Nifti1Image:
    """Centre une boîte de taille fixe sur le champ CT."""
    spacing = nib.affines.voxel_sizes(image.affine)
    shape = np.ceil(np.array(size_mm) / spacing).astype(int)
    start = (np.array(image.shape) - shape) // 2
    low = np.maximum(start, 0)
    high = np.minimum(start + shape, image.shape)
    if np.any(high <= low):
        raise ValueError("Le crop ne recouvre pas le CT.")
    data = np.full(tuple(shape), -1000, dtype=np.float32)
    source = tuple(slice(int(a), int(b)) for a, b in zip(low, high))
    target = tuple(slice(int(a), int(b)) for a, b in zip(low-start, high-start))
    data[target] = image.get_fdata(dtype=np.float32)[source]
    affine = image.affine.copy()
    affine[:3, 3] = nib.affines.apply_affine(affine, start)
    result = nib.Nifti1Image(data, affine)
    result.header.set_xyzt_units('mm')
    return result


def prepare_scan(scan: ScanSpec, cache: Path, spacing_mm: float,
                 crop_mm: tuple[float, float, float]) -> None:
    """Rééchantillonne en RAS et sauvegarde le crop avec son affine."""
    image = nib.load(scan.path)
    if len(image.shape) != 3:
        raise ValueError("Un CT scalaire 3D est attendu.")
    source = nib.Nifti1Image(image.get_fdata(dtype=np.float32), image.affine)
    resampled = resample_to_output(source, voxel_sizes=(spacing_mm,)*3, order=1, cval=-1000)
    cropped = crop_image(resampled, crop_mm)
    metadata = dict(mouse=scan.mouse, group=scan.group, path=str(scan.path),
                    source_shape=list(image.shape), source_affine=image.affine.tolist(),
                    affine=cropped.affine.tolist(), shape=list(cropped.shape),
                    spacing_mm=spacing_mm, crop_mm=crop_mm)
    cache.mkdir(parents=True, exist_ok=True)
    nib.save(cropped, cache / f'{scan.mouse}.nii.gz')
    (cache / f'{scan.mouse}.json').write_text(json.dumps(metadata), encoding='utf-8')
