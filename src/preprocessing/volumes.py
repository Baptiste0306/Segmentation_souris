"""Pipeline adapté de namijiang/AutoMICE, automice/preprocess.py (Apache-2.0).

Source : commit 548902fe225d4c7cba3062300f6b8a18a6b69266.
Seul changement de transformation : AddChanneld -> EnsureChannelFirstd,
avec channel_dim='no_channel', pour la compatibilité MONAI récent / Python 3.13.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import warnings

from monai.transforms import Compose, LoadImaged, EnsureChannelFirstd, Spacingd, ScaleIntensityRanged, ToTensord
import nibabel as nib
from nibabel.processing import resample_from_to
import numpy as np
import torch

from src.config import PreprocessingConfig


@dataclass
class PreparedVolume:
    original: nib.Nifti1Image
    tensor: torch.Tensor  # C, X, Y, Z on CPU
    affine: np.ndarray  # resampled voxel -> world, required for reprojection
    report: dict[str, Any]


def load_volume(path: str | Path) -> nib.Nifti1Image:
    """Charge un CT scalaire 3D et refuse les géométries invalides."""
    image = nib.load(str(path))
    if not isinstance(image, nib.Nifti1Image):
        raise ValueError("Un volume NIfTI-1 est attendu.")
    if len(image.shape) != 3 or min(image.shape) < 2:
        raise ValueError(f"CT 3D attendu, dimensions reçues : {image.shape}.")
    if not np.isfinite(image.affine).all() or abs(np.linalg.det(image.affine[:3, :3])) < 1e-12:
        raise ValueError("Affine non finie ou singulière.")
    spacing = nib.affines.voxel_sizes(image.affine)
    if not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError("Espacement des voxels invalide.")
    units = image.header.get_xyzt_units()[0]
    if units not in ("mm", "unknown"):
        raise ValueError(f"Unités spatiales {units!r} : convertir en mm avant AutoMICE.")
    return image


def inspect_volume(image: nib.Nifti1Image) -> dict[str, Any]:
    """Contrôles géométriques et statistiques ; ne certifie pas l'étalonnage HU."""
    data = image.get_fdata(dtype=np.float32, caching="unchanged")
    if not np.isfinite(data).all():
        raise ValueError("Le volume contient des intensités NaN ou infinies.")
    notes = []
    units = image.header.get_xyzt_units()[0]
    if units == "unknown":
        notes.append("Unités spatiales absentes : valeurs interprétées en mm, à confirmer.")
    if float(data.min()) >= 0:
        notes.append("Aucune intensité négative : vérifier la calibration HU du scanner (air ~ -1000 HU).")
    if float(data.min()) == float(data.max()):
        notes.append("Volume constant : segmentation non interprétable.")
    qform, qcode = image.get_qform(coded=True)
    sform, scode = image.get_sform(coded=True)
    if qcode and scode and not np.allclose(qform, sform, atol=1e-3):
        notes.append("qform et sform divergent ; l'affine choisie par NiBabel est utilisée.")
    spacing = nib.affines.voxel_sizes(image.affine)
    if not np.allclose(spacing, image.header.get_zooms()[:3], atol=1e-4):
        notes.append("Espacement de l'affine différent du pixdim de l'en-tête.")
    for note in notes:
        warnings.warn(note, UserWarning, stacklevel=2)
    return {
        "shape": list(image.shape),
        "orientation": list(nib.aff2axcodes(image.affine)),
        "spacing_mm": spacing.tolist(),
        "header_spacing": list(map(float, image.header.get_zooms()[:3])),
        "spatial_units": units,
        "affine": image.affine.tolist(),
        "qform_code": int(qcode), "sform_code": int(scode),
        "intensity_min": float(data.min()), "intensity_max": float(data.max()),
        "percentiles_1_50_99": np.percentile(data, [1, 50, 99]).tolist(),
        "warnings": notes,
    }


def preprocess_volume(path: str | Path, config: PreprocessingConfig) -> PreparedVolume:
    original = load_volume(path)
    report = inspect_volume(original)
    transform = Compose([
        LoadImaged(keys=["image"], reader="NibabelReader"),
        EnsureChannelFirstd(keys=["image"], channel_dim="no_channel"),
        Spacingd(keys="image", pixdim=config.spacing_mm, mode="bilinear"),
        ScaleIntensityRanged(keys=["image"], a_min=config.hu_min, a_max=config.hu_max,
                             b_min=config.normalized_min, b_max=config.normalized_max, clip=True),
        ToTensord(keys=["image"]),
    ])
    image = transform({"image": str(path)})["image"]
    affine = image.affine.detach().cpu().numpy().copy()
    tensor = image.as_tensor().to(dtype=torch.float32, device="cpu")
    report["resampled_shape"] = list(tensor.shape[1:])
    report["resampled_affine"] = affine.tolist()
    report["resampled_spacing_mm"] = nib.affines.voxel_sizes(affine).tolist()
    return PreparedVolume(original, tensor, affine, report)


def save_segmentation(labels: np.ndarray, prepared: PreparedVolume, path: str | Path) -> Path:
    """Reprojette les labels par plus proche voisin dans les coordonnées physiques."""
    if labels.shape != tuple(prepared.tensor.shape[1:]):
        raise ValueError("La segmentation ne correspond pas à la grille prétraitée.")
    if not np.isin(labels, np.arange(8)).all():
        raise ValueError("Labels attendus : entiers de 0 à 7.")
    source = nib.Nifti1Image(labels.astype(np.uint8), prepared.affine)
    original = prepared.original
    restored = resample_from_to(source, (original.shape, original.affine), order=0, mode="nearest")
    header = original.header.copy()
    header.set_data_dtype(np.uint8)
    header.set_slope_inter(1.0, 0.0)
    header["cal_min"], header["cal_max"] = 0, 7
    header.set_intent("label")
    result = nib.Nifti1Image(np.asarray(restored.dataobj, dtype=np.uint8), original.affine, header)
    for name in ("qform", "sform"):
        matrix, code = getattr(original, f"get_{name}")(coded=True)
        getattr(result, f"set_{name}")(matrix, int(code))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(result, str(path))
    return path
