"""Extraction des deux encodeurs sur les mêmes coupes et points."""
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import torch

from src.benchmark_data import Benchmark
from src.dino import volume_grid, encode_plane, load_dino
from src.study import VIEWS


class ResNetFeatures(torch.nn.Module):
    """Carte layer4 de ResNet18, sans moyenne globale ni classifieur."""
    def __init__(self) -> None:
        super().__init__()
        from torchvision.models import resnet18, ResNet18_Weights
        network = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.features = torch.nn.Sequential(*list(network.children())[:-2])
        self.config = SimpleNamespace(patch_size=32, hidden_size=512, num_register_tokens=-1)

    def forward(self, pixel_values: torch.Tensor) -> SimpleNamespace:
        features = self.features(pixel_values).flatten(2).transpose(1, 2)
        return SimpleNamespace(last_hidden_state=features)


def extract_pair(cache: Path, cfg: Benchmark) -> None:
    """Réutilise chaque NPZ terminé, indépendamment du modèle."""
    mice = json.loads((cache / "mice.json").read_text())
    for name in cfg.models:
        folder = cfg.run / "features" / name
        folder.mkdir(parents=True, exist_ok=True)
        model = None
        for mouse in mice:
            target = folder / f"{mouse}.npz"
            if target.exists():
                print(name, mouse, "embeddings déjà sauvegardés")
                continue
            if model is None:
                if not torch.cuda.is_available():
                    raise RuntimeError("Activer un GPU Colab pour extraire les embeddings.")
                model = load_dino(cfg) if name == "dinov3" else ResNetFeatures().eval().requires_grad_(False).cuda()
            image = nib.load(cache / f"{mouse}.nii.gz")
            volume = image.get_fdata(dtype=np.float32)
            body = np.asarray(nib.load(cache / f"{mouse}_body.nii.gz").dataobj) > 0
            xyz = volume_grid(image.shape, cfg.step, body)
            volume[~body] = -1000  # Le support ne doit pas influencer les coupes d'entrée.
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = perf_counter()
            views = {v: encode_plane(volume, xyz, axis, model, cfg)
                     for v, axis in zip(VIEWS, (2, 0, 1))}
            torch.cuda.synchronize()
            metrics = {"seconds": perf_counter()-started,
                       "gpu": torch.cuda.get_device_name(),
                       "peak_allocated_MiB": torch.cuda.max_memory_allocated()/2**20,
                       "peak_reserved_MiB": torch.cuda.max_memory_reserved()/2**20}
            temp = target.with_suffix(".tmp.npz")
            np.savez(temp, xyz=xyz, affine=image.affine, shape=image.shape,
                     mm=nib.affines.apply_affine(image.affine, xyz),
                     benchmark=json.dumps(metrics), **views, multi=np.concatenate(list(views.values()), 1))
            temp.replace(target)
            print(name, mouse, metrics)
        del model
        torch.cuda.empty_cache()
