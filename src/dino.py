"""Une inférence par coupe utile. Chaque point lit son patch dans les trois plans."""
import json
from pathlib import Path
from time import perf_counter

import nibabel as nib
import numpy as np
import torch

from src.study import MASKS, MODEL, Study, VIEWS

PATCH = 16


def load_dino(cfg: Study) -> torch.nn.Module:
    from transformers import AutoModel
    if not torch.cuda.is_available():
        raise RuntimeError("Activer un GPU dans Colab.")
    model = AutoModel.from_pretrained(MODEL, revision=cfg.revision)
    if model.config.patch_size != PATCH or model.config.hidden_size != 384:
        raise ValueError("DINOv3 ViT-S/16 attendu.")
    return model.eval().requires_grad_(False).cuda()


def body_grid(body: np.ndarray, step: int) -> np.ndarray:
    start = ((np.array(body.shape) - 1) % step) // 2
    slices = tuple(slice(int(i), None, step) for i in start)
    points = np.argwhere(body[slices]) * step + start
    if not len(points):
        raise ValueError("Grille vide, réduire le pas.")
    return points


@torch.inference_mode()
def encode_plane(volume: np.ndarray, xyz: np.ndarray, axis: int,
                 model: torch.nn.Module, cfg: Study) -> np.ndarray:
    """Lignes et colonnes suivent les axes restants en ordre inverse."""
    device = next(model.parameters()).device
    stack = np.moveaxis(volume, axis, 0).transpose(0, 2, 1)
    rows, cols = np.delete(xyz, axis, axis=1).T[::-1]
    dh, dw = (-np.array(stack.shape[1:])) % PATCH
    width = (stack.shape[2] + dw) // PATCH
    patches = ((rows + dh // 2) // PATCH) * width + (cols + dw // 2) // PATCH
    levels = np.unique(xyz[:, axis])
    output = np.empty((len(xyz), 384), dtype=np.float16)
    mean = torch.tensor([.485, .456, .406], device=device)[:, None, None]
    std = torch.tensor([.229, .224, .225], device=device)[:, None, None]
    lo, hi = cfg.window
    for start in range(0, len(levels), cfg.batch):
        batch = levels[start:start + cfg.batch]
        images = torch.as_tensor(stack[batch], device=device, dtype=torch.float32)
        images = ((images - lo) / (hi - lo)).clamp_(0, 1)
        images = torch.nn.functional.pad(images, (dw//2, dw-dw//2, dh//2, dh-dh//2))
        rgb = (images[:, None] - mean) / std
        with torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.float16):
            tokens = model(pixel_values=rgb).last_hidden_state[:, 1 + model.config.num_register_tokens:]
        ids = np.flatnonzero(np.isin(xyz[:, axis], batch))
        slices = np.searchsorted(batch, xyz[ids, axis])
        output[ids] = tokens[slices, patches[ids]].half().cpu().numpy()
    if not np.isfinite(output).all():
        raise ValueError("Embeddings non finis.")
    return output


def extract_mouse(cache: Path, mouse: str, model: torch.nn.Module, cfg: Study) -> dict:
    meta = json.loads((cache / f"{mouse}.json").read_text())
    volume = nib.load(cache / f"{mouse}.nii.gz").get_fdata(dtype=np.float32)
    body = np.asarray(nib.load(cache / f"{mouse}_body.nii.gz").dataobj) > 0
    volume[~body] = cfg.window[0]
    xyz = body_grid(body, cfg.step)
    labels = {kind: np.asarray(nib.load(cache / f"{mouse}_{kind}.nii.gz").dataobj)[tuple(xyz.T)]
              for kind in MASKS}
    gpu = next(model.parameters()).is_cuda
    if gpu:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    views = {name: encode_plane(volume, xyz, axis, model, cfg)
             for name, axis in zip(VIEWS, (2, 0, 1))}
    if gpu:
        torch.cuda.synchronize()
    metrics = dict(mouse=mouse, points=len(xyz), seconds=perf_counter() - start,
                   slices=sum(len(np.unique(a)) for a in xyz.T),
                   gpu=torch.cuda.get_device_name() if gpu else None,
                   peak_MiB=torch.cuda.max_memory_allocated() / 2**20 if gpu else None)
    target = cfg.run / f"{mouse}.npz"
    temp = target.with_suffix(".tmp.npz")
    np.savez(temp, mouse=mouse, scanner=meta["group"], xyz=xyz, affine=meta["affine"],
             mm=nib.affines.apply_affine(np.array(meta["affine"]), xyz),
             metadata=json.dumps(meta), benchmark=json.dumps(metrics), **labels, **views,
             multi=np.concatenate(list(views.values()), axis=1))
    temp.replace(target)
    return metrics


def extract(cache: Path, cfg: Study, benchmark: bool = False) -> None:
    mice = json.loads((cache / "mice.json").read_text())
    cfg.run.mkdir(exist_ok=True, parents=True)
    (cfg.run / "settings.json").write_text(cfg.model_dump_json(indent=2))
    model = None
    for mouse in mice[:1] if benchmark else mice:
        path = cfg.run / f"{mouse}.npz"
        if path.exists():
            with np.load(path) as data:
                print("Cache", json.loads(str(data["benchmark"])))
            continue
        if model is None:
            model = load_dino(cfg)
        print(extract_mouse(cache, mouse, model, cfg))
    if not benchmark:
        (cfg.run / "mice.json").write_text(json.dumps(mice))
