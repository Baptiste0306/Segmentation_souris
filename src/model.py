"""Factory adaptée de namijiang/AutoMICE, automice/model.py (Apache-2.0).

Source : commit 548902fe225d4c7cba3062300f6b8a18a6b69266.
Les arguments SwinUNETR sont inchangés ; chargement weights_only ajouté.
"""
from pathlib import Path
from typing import Any
import warnings

from monai.networks.nets import SwinUNETR
from huggingface_hub import hf_hub_download
import numpy as np
import torch

from src.config import ModelConfig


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
    with torch.serialization.safe_globals([np.core.multiarray.scalar, np.dtype, np.dtypes.Float32DType]):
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
        feature_size=config.feature_size, img_size=config.img_size,
        use_checkpoint=config.use_checkpoint,
        drop_rate=config.drop_rate, attn_drop_rate=config.attn_drop_rate,
        dropout_path_rate=config.dropout_path_rate,
    )
    model.load_state_dict(state, strict=True)
    report = {
        "repo_id": config.repo_id, "revision": config.revision, "filename": config.filename,
        "checkpoint_keys": list(checkpoint) if "state_dict" in checkpoint else ["raw_state_dict"],
        "metadata": metadata, "strict_load": True,
        "contrast_status": config.contrast_status,
        "contrast_note": "L'origine NACT/CECT du model.pt public n'est pas certifiée par les sources de la release.",
    }
    warnings.warn(report["contrast_note"], UserWarning, stacklevel=2)
    return model.eval().to(device), report
