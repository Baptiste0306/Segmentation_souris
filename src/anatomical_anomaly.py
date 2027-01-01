"""Embeddings multivues sur la grille physique de la souris saine."""
from pathlib import Path
from typing import Literal

import nibabel as nib
import numpy as np
from pydantic import Field, PositiveInt
from scipy import ndimage as ndi
import torch
import yaml

from src.benchmark_data import Benchmark, load_benchmark
from src.benchmark_features import ResNetFeatures
from src.config import Settings
from src.dino import encode_plane, load_dino, volume_grid
from src.preprocessing.body import body_mask
from src.preprocessing.crop import resample_ct
from src.registration import Registration, cache_key, on_grid, reference_grid, signature
from src.rigid import project


class Anomaly(Settings):
    step: PositiveInt
    margin_mm: float = Field(default=0, ge=0, allow_inf_nan=False)
    pooling_mm: list[Literal[0, 2, 4]] = Field(min_length=1)
    search_mm: list[Literal[0, 1, 3, 5, "global"]] = Field(min_length=1)
    batch_points: PositiveInt
    threshold: float = Field(ge=0, le=2)
    root: Path
    benchmark: Benchmark


def setup_anomaly(cfg: Registration, results: dict, path: str = "configs/anatomical_anomaly.yaml") -> Anomaly:
    """Identifie la grille, les CT, les transformations et les réglages des encodeurs."""
    settings = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    benchmark = load_benchmark()
    sources = {m: signature(cfg.ct(m)) for m in cfg.scans}
    matrices = {m: result["matrix"] for m, result in results.items()}
    key = cache_key("anatomy-v1", cfg.reference, sources, matrices, cfg.spacing_mm,
                    benchmark.spacing_mm, benchmark.body_mask.model_dump(), benchmark.window,
                    benchmark.revision, settings["step"], max(settings["pooling_mm"]))
    if settings.get("margin_mm", 0):
        key = cache_key(key, float(settings["margin_mm"]))
    return Anomaly(**settings, root=cfg.output / "anomalies" / key, benchmark=benchmark)


def detection_mask(strict: np.ndarray, spacing_mm: float, margin_mm: float) -> np.ndarray:
    """Étend le corps en 3D selon la distance euclidienne au masque strict."""
    if margin_mm == 0:
        return strict
    distance = ndi.distance_transform_edt(~strict, sampling=spacing_mm)
    return distance <= margin_mm + 1e-6


def save_arrays(path: Path, **arrays: object) -> None:
    """Publie uniquement les fichiers entièrement écrits."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.npz")
    np.savez(temp, **arrays)
    temp.replace(path)


def prepare_anatomy(cfg: Registration, results: dict, study: Anomaly) -> None:
    """Recalage du CT et du masque corporel avec la même transformation rigide."""
    grid = reference_grid(cfg)
    b = study.benchmark
    for mouse in cfg.scans:
        folder = study.root / mouse
        target = folder / "grid.npz"
        if target.exists():
            continue
        matrix = np.eye(4) if mouse == cfg.reference else np.array(results[mouse]["matrix"])
        image = resample_ct(cfg.ct(mouse), b.spacing_mm)
        body = body_mask(image.get_fdata(dtype=np.float32), b.body_mask)
        expanded = detection_mask(body, b.spacing_mm, study.margin_mm)
        inside = project(expanded, image.affine, grid, matrix)
        del image, body
        ct = on_grid(cfg.ct(mouse), grid, matrix, ct=True)
        folder.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(ct, grid[1]), folder / "ct.nii.gz")
        nib.save(nib.Nifti1Image(inside, grid[1]), folder / "body.nii.gz")
        xyz = volume_grid(grid[0], study.step)
        centers = inside[tuple(xyz.T)].astype(bool)
        if not centers.any():
            raise ValueError(f"{mouse} hors de la grille de référence")
        # Encoder aussi le fond accessible au plus grand voisinage sphérique.
        shape = tuple(len(np.unique(axis)) for axis in xyz.T)
        pitch = study.step * cfg.spacing_mm
        distance = ndi.distance_transform_edt(~centers.reshape(shape), sampling=pitch)
        keep = distance.ravel() <= max(study.pooling_mm) + 1e-6
        save_arrays(target, xyz=xyz[keep], centers=centers[keep], affine=grid[1],
                    pitch=pitch, matrix=matrix, shape=grid[0])


def extract_anatomy(cfg: Registration, results: dict, study: Anomaly) -> None:
    """Une passe par coupe utile et par encodeur, indépendante des scores."""
    prepare_anatomy(cfg, results, study)
    b = study.benchmark
    for name in b.models:
        model = None
        for mouse in cfg.scans:
            folder = study.root / mouse
            target = folder / f"{name}.npz"
            if target.exists():
                continue
            if model is None:
                if not torch.cuda.is_available():
                    raise RuntimeError("Activer le GPU Colab pour extraire les embeddings.")
                model = load_dino(b) if name == "dinov3" else ResNetFeatures().eval().requires_grad_(False).cuda()
            print(mouse, name, flush=True)
            volume = nib.load(folder / "ct.nii.gz").get_fdata(dtype=np.float32)
            volume[np.asarray(nib.load(folder / "body.nii.gz").dataobj) == 0] = -1000
            with np.load(folder / "grid.npz") as grid:
                xyz = grid["xyz"]
            views = [encode_plane(volume, xyz, axis, model, b) for axis in (2, 0, 1)]
            save_arrays(target, multi=np.concatenate(views, axis=1))
            del views, volume
        del model
        torch.cuda.empty_cache()
