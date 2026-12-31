"""Une inférence par coupe utile. Chaque point lit son patch dans les trois plans."""

import numpy as np
import torch

from src.study import MODEL, Study

PATCH = 16


def load_dino(cfg: Study) -> torch.nn.Module:
    from transformers import AutoModel
    if not torch.cuda.is_available():
        raise RuntimeError("Activer un GPU dans Colab.")
    model = AutoModel.from_pretrained(MODEL, revision=cfg.revision)
    if model.config.patch_size != PATCH or model.config.hidden_size != 384:
        raise ValueError("DINOv3 ViT-S/16 attendu.")
    return model.eval().requires_grad_(False).cuda()


def volume_grid(shape: tuple[int, ...], step: int, mask: np.ndarray | None = None) -> np.ndarray:
    """Échantillonne le crop, puis garde les positions du masque s'il est fourni."""
    start = ((np.array(shape) - 1) % step) // 2
    axes = [np.arange(int(i), n, step) for i, n in zip(start, shape)]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    if mask is not None:
        if mask.shape != tuple(shape):
            raise ValueError("La grille et le masque doivent avoir la même forme.")
        points = points[mask[tuple(points.T)]]
    if not len(points):
        raise ValueError("Grille vide, réduire le pas.")
    return points


@torch.inference_mode()
def encode_plane(volume: np.ndarray, xyz: np.ndarray, axis: int,
                 model: torch.nn.Module, cfg: Study) -> np.ndarray:
    """Lignes et colonnes suivent les axes restants en ordre inverse."""
    device = next(model.parameters()).device
    stride = getattr(model.config, 'patch_size', PATCH)
    stack = np.moveaxis(volume, axis, 0).transpose(0, 2, 1)
    rows, cols = np.delete(xyz, axis, axis=1).T[::-1]
    dh, dw = (-np.array(stack.shape[1:])) % stride
    width = (stack.shape[2] + dw) // stride
    patches = ((rows + dh // 2) // stride) * width + (cols + dw // 2) // stride
    levels = np.unique(xyz[:, axis])
    output = np.empty((len(xyz), getattr(model.config, 'hidden_size', 384)), dtype=np.float16)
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
