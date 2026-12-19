"""Factory adaptée de namijiang/AutoMICE, automice/model.py (Apache-2.0).

Source : commit 548902fe225d4c7cba3062300f6b8a18a6b69266.
Architecture historique conservée avec l'API MONAI 1.5.1 sans img_size.
"""
from pathlib import Path
from typing import Any
import warnings

from monai.networks.nets import SwinUNETR
from monai.networks.nets.swin_unetr import PatchMerging
from huggingface_hub import hf_hub_download
import numpy as np
from numpy._core.multiarray import scalar as numpy_scalar
import torch

from src.config import ModelConfig


class AutoMICEPatchMerging(PatchMerging):
    """Regroupement 3D de MONAI 1.2, requis par les poids AutoMICE.

    Adapté de MONAI 1.2, monai/networks/nets/swin_unetr.py.
    Copyright (c) MONAI Consortium, Apache-2.0 (voir LICENSE-AutoMICE).
    Les doublons historiques sont intentionnels : la correction des versions
    récentes change les prédictions même si le state_dict se charge strictement.
    L'initialisation des couches reste celle de MONAI ; seul l'ordre 3D est repris.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, depth, height, width, _ = x.shape
        if depth % 2 or height % 2 or width % 2:
            x = torch.nn.functional.pad(x, (0, 0, 0, width % 2, 0, height % 2, 0, depth % 2))
        x = torch.cat([
            x[:, 0::2, 0::2, 0::2, :],
            x[:, 1::2, 0::2, 0::2, :],
            x[:, 0::2, 1::2, 0::2, :],
            x[:, 0::2, 0::2, 1::2, :],
            x[:, 1::2, 0::2, 1::2, :],
            x[:, 0::2, 1::2, 0::2, :],
            x[:, 0::2, 0::2, 1::2, :],
            x[:, 1::2, 1::2, 1::2, :],
        ], dim=-1)
        return self.reduction(self.norm(x))


def download_checkpoint(config: ModelConfig, cache_dir: str | Path = ".cache/huggingface") -> Path:
    return Path(hf_hub_download(
        repo_id=config.repo_id, filename=config.filename,
        revision=config.revision, cache_dir=str(cache_dir),
    ))


def load_model(path: str | Path, config: ModelConfig, device: str) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Ne déduit jamais le type de contraste à partir de la seule architecture."""
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("GPU CUDA indisponible : sélectionner un GPU T4 dans Colab.")
    # La release contient best_acc sous forme de scalaire NumPy float32.
    # Autorisations ciblées pour cette métadonnée, sans pickle non restreint.
    # NumPy 2 renomme numpy.core en numpy._core ; le fichier officiel garde
    # l'ancien chemin. L'alias est local au chargement de cette métadonnée.
    with torch.serialization.safe_globals([
        (numpy_scalar, "numpy.core.multiarray.scalar"),
        numpy_scalar, np.dtype, np.dtypes.Float32DType,
    ]):
        checkpoint = torch.load(str(path), map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError("Le checkpoint doit contenir un state_dict.")
    state = checkpoint.get("state_dict", checkpoint)
    metadata = {}
    for key, value in checkpoint.items():
        if isinstance(value, np.generic):
            value = value.item()
        if key != "state_dict" and isinstance(value, (str, int, float, bool, type(None))):
            metadata[key] = value
    model = SwinUNETR(
        in_channels=config.in_channels, out_channels=config.out_channels,
        feature_size=config.feature_size, patch_size=config.patch_size,
        downsample=AutoMICEPatchMerging, use_v2=config.use_v2,
        use_checkpoint=config.use_checkpoint,
        drop_rate=config.drop_rate, attn_drop_rate=config.attn_drop_rate,
        dropout_path_rate=config.dropout_path_rate,
    )
    model.load_state_dict(state, strict=True)
    report = {
        "repo_id": config.repo_id, "revision": config.revision, "filename": config.filename,
        "checkpoint_keys": list(checkpoint) if "state_dict" in checkpoint else ["raw_state_dict"],
        "metadata": metadata, "strict_load": True,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "downsample": config.downsample,
        "contrast_status": config.contrast_status,
        "contrast_note": "L'origine NACT/CECT du model.pt public n'est pas certifiée par les sources de la release.",
    }
    warnings.warn(report["contrast_note"], UserWarning, stacklevel=2)
    return model.eval().to(device), report
