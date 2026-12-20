"""Grilles XYZC, centrées sur les blocs de voxels du Swin."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from tqdm.auto import tqdm

from src.cohort import Cohort
from src.config import Bounds, Config
from src.model import download_checkpoint, load_model
from src.preprocessing.volumes import PreparedVolume, load_volume, preprocess_volume

LEVELS = {36: 2, 72: 4, 144: 8, 288: 16, 576: 32}


def preview_crops(cohort: Cohort, cfg: Config) -> None:
    """Projection axiale des références et du premier CT de test."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig, axes = plt.subplots(5, 5, figsize=(13, 12))
    for axis in axes.flat:
        axis.axis("off")
    paths = cohort["train"] + cohort["validation"] + cohort["test"][:1]
    for axis, path in zip(axes.flat, paths):
        image = load_volume(path)
        group = "test" if path in cohort["test"] else "train"
        (x, right), (y, top), _ = crop_bounds(image.shape, group, cfg)
        projection = np.asarray(image.dataobj).mean(axis=2)
        axis.imshow(projection.T, cmap="gray", origin="lower")
        axis.add_patch(Rectangle((x, y), right - x, top - y, fill=False, edgecolor="orange"))
        axis.set_title(path.name.split("_")[0])
    fig.tight_layout()
    plt.show()


def load_encoder(cfg: Config) -> torch.nn.Module:
    model, _ = load_model(download_checkpoint(cfg.model), cfg.model, "cpu")
    return model.swinViT.requires_grad_(False).eval().to(cfg.inference.device)


def crop_bounds(shape: tuple[int, ...], group: str, cfg: Config) -> Bounds:
    if group == "test":
        if shape != (300, 300, 729):
            raise ValueError(f"Géométrie CT 23 à vérifier : {shape}")
        return cfg.anomaly.test_crop
    return tuple((left, n - right) for n, (left, right) in zip(shape, cfg.anomaly.reference_margins))


def crop_volume(volume: PreparedVolume, bounds: Bounds) -> tuple[torch.Tensor, np.ndarray]:
    """Convertit les limites originales en indices de la grille AutoMICE."""
    corners = np.array(bounds).T
    if np.any(corners[0] < 0) or np.any(corners[1] > volume.original.shape) or np.any(corners[1] <= corners[0]):
        raise ValueError(f"Crop invalide : {bounds}")
    transform = np.linalg.solve(volume.affine, volume.original.affine)
    start = np.floor(transform[:3, :3] @ corners[0] + transform[:3, 3]).astype(int).clip(0)
    stop = np.ceil(transform[:3, :3] @ corners[1] + transform[:3, 3]).astype(int)
    region = tuple(map(slice, start, stop))
    shift = np.eye(4)
    shift[:3, 3] = start
    return volume.tensor[(slice(None), *region)], volume.affine @ shift


def token_affine(affine: np.ndarray, stride: int) -> np.ndarray:
    transform = np.diag([stride, stride, stride, 1.0])
    transform[:3, 3] = (stride - 1) / 2
    return affine @ transform


@torch.inference_mode()
def merge_windows(image: torch.Tensor, encoder: torch.nn.Module, device: str,
                  overlap: float, size: int = 128) -> dict[int, np.ndarray]:
    """Complète uniquement à droite pour garder des origines multiples de 32."""
    if overlap not in (0.25, 0.5) or size != 128:
        raise ValueError("Fenêtres 128³ et recouvrement 0.25 ou 0.5 requis.")
    step = int(size * (1 - overlap))
    shape = np.array(image.shape[1:])
    starts = [range(0, max(0, n - size) + step, step) for n in shape]
    sums, counts = {}, {}
    for channels, stride in LEVELS.items():
        grid = tuple((shape + stride - 1) // stride)
        sums[channels] = np.zeros((*grid, channels), np.float32)
        counts[channels] = np.zeros((*grid, 1), np.uint8)

    for origin in product(*starts):
        region = tuple(slice(i, i + size) for i in origin)
        patch = image[(slice(None), *region)]
        padding = [v for n in reversed(patch.shape[1:]) for v in (0, size - n)]
        patch = torch.nn.functional.pad(patch, padding)
        outputs = encoder(patch[None].to(device), normalize=False)
        for (channels, stride), features in zip(LEVELS.items(), outputs, strict=True):
            if tuple(features.shape) != (1, channels, *((size // stride,) * 3)):
                raise ValueError(f"Sortie Swin inattendue : {features.shape}")
            region = tuple(slice(i // stride, (i + size) // stride) for i in origin)
            target = sums[channels][region]
            valid = tuple(map(slice, target.shape[:3]))
            target += features[0].movedim(0, -1)[valid].cpu().numpy()
            counts[channels][region] += 1
    for channels in LEVELS:
        sums[channels] /= counts[channels]
        sums[channels] = sums[channels].astype(np.float16)
    return sums


def fingerprint(*values: object) -> str:
    return sha256(json.dumps(values, sort_keys=True, default=str).encode()).hexdigest()[:16]


def extract_scan(path: Path, group: str, encoder: torch.nn.Module, cfg: Config,
                 overlap: float) -> Path:
    a = cfg.anomaly
    crop = a.test_crop if group == "test" else a.reference_margins
    key = fingerprint(cfg.model.model_dump(), cfg.preprocessing.model_dump(), crop, overlap,
                      path.name, path.stat().st_size, path.stat().st_mtime_ns if group == "test" else a.url)
    folder = a.output_dir / "grids" / f"{path.name}-{key}"
    folder.mkdir(parents=True, exist_ok=True)
    metadata = folder / "metadata.json"
    if metadata.exists() and all((folder / f"{c}.npy").exists() for c in LEVELS):
        return folder

    volume = preprocess_volume(path, cfg.preprocessing)
    bounds = crop_bounds(volume.original.shape, group, cfg)
    image, affine = crop_volume(volume, bounds)
    device = cfg.inference.device
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    grids = merge_windows(image, encoder, device, overlap, cfg.inference.roi_size[0])
    if device == "cuda":
        torch.cuda.synchronize()
    report = dict(volume.report, scan=path.name, crop=bounds, overlap=overlap,
                  crop_shape=list(image.shape[1:]), crop_affine=affine.tolist(),
                  seconds=perf_counter() - start, revision=cfg.model.revision,
                  gpu_peak_mb=torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else 0,
                  grids={})
    for channels, grid in grids.items():
        np.save(folder / f"{channels}.npy", grid)
        report["grids"][channels] = dict(shape=grid.shape, affine=token_affine(affine, LEVELS[channels]).tolist())
    temp = metadata.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2))
    temp.replace(metadata)
    return folder


def benchmark_overlap(path: Path, encoder: torch.nn.Module, cfg: Config) -> None:
    for overlap in (0.25, 0.5):
        folder = extract_scan(path, "test", encoder, cfg, overlap)
        report = json.loads((folder / "metadata.json").read_text())
        print(f"{overlap:.0%}  {report['seconds']:.2f} s  {report['gpu_peak_mb']:.0f} Mio GPU")


def extract_all(cohort: Cohort, encoder: torch.nn.Module, cfg: Config, overlap: float) -> Cohort:
    return {group: [extract_scan(p, group, encoder, cfg, overlap) for p in tqdm(paths, desc=group)]
            for group, paths in cohort.items()}
