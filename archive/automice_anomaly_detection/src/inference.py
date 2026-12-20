"""Inférence seule, avec le sliding window MONAI employé par AutoMICE."""
from contextlib import nullcontext
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter
from typing import Any

from monai.inferers import sliding_window_inference
import nibabel as nib
import numpy as np
import torch

from src.config import Config, InferenceConfig
from src.preprocessing import PreparedVolume, preprocess_volume, save_segmentation

# Table officielle AutoMICE/automice/labels.py, Apache-2.0, même commit que src/model.py.
LABEL_NAMES = {0: "background", 1: "bladder", 2: "lung", 3: "heart", 4: "liver",
               5: "intestine", 6: "kidney", 7: "spleen"}


def predict(model: torch.nn.Module, prepared: PreparedVolume, config: InferenceConfig) -> tuple[np.ndarray, dict[str, Any]]:
    if config.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA indisponible : sélectionner un GPU dans Colab.")
    if next(model.parameters()).device.type != config.device:
        raise ValueError("Le modèle et la configuration doivent utiliser le même périphérique.")
    gpu = config.device == "cuda"
    if gpu:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    context = torch.autocast("cuda", dtype=torch.float16) if gpu and config.amp else nullcontext()
    try:
        with torch.inference_mode(), context:
            logits = sliding_window_inference(
                inputs=prepared.tensor.unsqueeze(0), roi_size=config.roi_size,
                sw_batch_size=config.sw_batch_size, predictor=model,
                overlap=config.overlap, mode=config.blending,
                sw_device=config.device, device=config.output_device, progress=True,
            )
            # argmax(softmax(logits)) == argmax(logits), sans copie des probabilités.
            labels = logits.argmax(dim=1)[0].to(device="cpu", dtype=torch.uint8).numpy()
        if gpu:
            torch.cuda.synchronize()
    except torch.cuda.OutOfMemoryError as exc:
        raise RuntimeError(
            "Mémoire GPU insuffisante. Garder sw_batch_size=1 et output_device=cpu ; "
            "libérer les autres modèles ou activer inference.amp dans le YAML."
        ) from exc
    metrics = {
        "inference_seconds": perf_counter() - started,
        "gpu_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20 if gpu else None,
        "gpu_peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20 if gpu else None,
        "gpu_name": torch.cuda.get_device_name() if gpu else None,
        "device": config.device, "amp": config.amp,
    }
    return labels, metrics


def segment_scan(input_path: str | Path, output_dir: str | Path, model: torch.nn.Module,
                 config: Config, checkpoint_report: dict[str, Any]) -> dict[str, Any]:
    """Prétraite, segmente et écrit le masque original + un compte rendu JSON."""
    started = perf_counter()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    name = Path(input_path).name.removesuffix(".gz").removesuffix(".nii")
    output_path = output_dir / f"{name}_seg.nii.gz"
    if output_path.exists():
        raise FileExistsError(f"Résultat déjà présent : {output_path}. Choisir un autre dossier de sortie.")
    prepared = preprocess_volume(input_path, config.preprocessing)
    labels, metrics = predict(model, prepared, config.inference)
    save_segmentation(labels, prepared, output_path)
    # La table de volumes est calculée sur la grille originale.
    saved = nib.load(str(output_path))
    values, counts = np.unique(np.asarray(saved.dataobj), return_counts=True)
    voxel_mm3 = abs(float(np.linalg.det(saved.affine[:3, :3])))
    counts_by_label = dict(zip(values.tolist(), counts.tolist()))
    report = {
        "input": str(input_path), "segmentation": str(output_path),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "preprocessing": prepared.report, "checkpoint": checkpoint_report,
        "metrics": {**metrics, "total_seconds": perf_counter() - started},
        "labels": [
            {"id": i, "name": name, "voxels": counts_by_label.get(i, 0),
             "volume_mm3": counts_by_label.get(i, 0) * voxel_mm3}
            for i, name in LABEL_NAMES.items()
        ],
        "config": config.model_dump(mode="json"),
        "versions": _versions(),
    }
    report_path = output_path.with_name(output_path.name.removesuffix(".nii.gz") + ".json")
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def _versions() -> dict[str, str]:
    from importlib.metadata import version
    return {name: version(name) for name in ("torch", "monai", "nibabel", "numpy")}
