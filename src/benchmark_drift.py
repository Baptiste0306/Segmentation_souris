"""Parcours optionnel AutoMICE, puis analyse des embeddings déjà extraits."""
from hashlib import sha256
import json
from pathlib import Path

import nibabel as nib
from nibabel.processing import resample_from_to
import numpy as np

from src.anatomy import clean_masks
from src.benchmark_data import Benchmark
from src.config import load_config
from src.preprocessing.crop import ScanSpec
from src.study import MASKS, Study


def segment_pair(cfg: Benchmark) -> Path:
    """Segmente les CT natifs et projette les organes sur les CT communs."""
    from src.inference import segment_scan
    from src.model import download_checkpoint, load_model

    auto = load_config()
    key = sha256((auto.model_dump_json() + str((cfg.opening_mm, cfg.erosion_mm, cfg.min_mm3))).encode()).hexdigest()[:12]
    folder = cfg.run / "anatomy" / key
    folder.mkdir(exist_ok=True, parents=True)
    cache = cfg.run / "prepared"
    scans = [ScanSpec.model_validate(s) for s in json.loads((cache / "scans.json").read_text())]
    model = None
    for scan in scans:
        if (folder / f"{scan.mouse}.ready").exists():
            continue
        path = folder / (scan.path.name.split(".nii")[0] + "_seg.nii.gz")
        if not path.exists():
            if model is None:
                model, report = load_model(download_checkpoint(auto.model), auto.model, auto.inference.device)
            segment_scan(scan.path, folder, model, auto, report)
        image = nib.load(cache / f"{scan.mouse}.nii.gz")
        labels = np.asarray(resample_from_to(nib.load(path), image, order=0).dataobj, dtype=np.uint8)
        body = np.asarray(nib.load(cache / f"{scan.mouse}_body.nii.gz").dataobj) > 0
        for kind, mask in clean_masks(np.where(body, labels, 0), cfg).items():
            nib.save(nib.Nifti1Image(mask, image.affine), folder / f"{scan.mouse}_{kind}.nii.gz")
        (folder / f"{scan.mouse}.ready").touch()
    return folder


def review_organs(cfg: Benchmark, folder: Path) -> None:
    """Vérifie les trois types de masques avant les comparaisons."""
    from IPython.display import display
    import ipywidgets as w
    from src.visualization import view_segmentation

    cache = cfg.run / "prepared"
    settings = load_config().visualization.model_copy(update={"hu_window": cfg.window})

    @w.interact(mouse=json.loads((cache / "mice.json").read_text()), kind=list(MASKS))
    def inspect(mouse: str, kind: str) -> None:
        display(view_segmentation(cache / f"{mouse}.nii.gz", folder / f"{mouse}_{kind}.nii.gz", settings))


def drift_study(cfg: Benchmark, folder: Path, model: str) -> Study:
    """Associe les organes aux points sauvegardés, sans nouvelle inférence."""
    cache = cfg.run / "prepared"
    scans = json.loads((cache / "scans.json").read_text())
    values = {key: value for key, value in cfg.model_dump().items() if key in Study.model_fields}
    values["output"] = folder / "drift" / model
    settings = Study.model_validate(values)
    settings.analysis.pair = tuple(s["mouse"] for s in scans)
    settings.run.mkdir(exist_ok=True, parents=True)
    for scan in scans:
        mouse = scan["mouse"]
        target = settings.run / f"{mouse}.npz"
        if target.exists():
            continue
        with np.load(cfg.run / "features" / model / f"{mouse}.npz") as source:
            data = dict(source)
        xyz = data["xyz"]
        labels = {kind: np.asarray(nib.load(folder / f"{mouse}_{kind}.nii.gz").dataobj)[tuple(xyz.T)]
                  for kind in MASKS}
        np.savez(target, **data, **labels, mouse=mouse, scanner=scan["group"])
    (settings.run / "mice.json").write_text(json.dumps([s["mouse"] for s in scans]))
    return settings


def analyze_drift(cfg: Benchmark, folder: Path, model: str = "dinov3") -> None:
    """Réutilise les statistiques et PCA du notebook DINOv3 existant."""
    from src.statistics import analyze
    from src.plots import explore
    settings = drift_study(cfg, folder, model)
    explore(settings, analyze(settings))
