"""Une boîte par corps. Les labels sont projetés après recadrage."""
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
from zipfile import ZipFile

import nibabel as nib
from nibabel.processing import resample_from_to
import numpy as np
from scipy import ndimage as ndi

from src.cohort import download_reference, select_pairs
from src.config import load_config
from src.data import list_scans
from src.domain_shift import ScanSpec, StudyConfig, prepare_scan
from src.study import MASKS, ORGANS, Study


def select_local(cfg: Study) -> list[ScanSpec]:
    mice = {}
    for path in list_scans(cfg.input_dir):
        match = re.fullmatch(r"(23S\d+)_.*FDG_ct\.nii(?:\.gz)?", path.name, re.I)
        if match:
            mouse = match[1].upper()
            mice.setdefault(mouse, ScanSpec(mouse=mouse, group="23S", path=path))
    if len(mice) < cfg.count:
        raise ValueError(f"{len(mice)} souris 23S FDG disponibles pour {cfg.count} demandées.")
    return sorted(mice.values(), key=lambda s: int(s.mouse[3:]))[:cfg.count]


def reference_scans(cfg: Study) -> list[ScanSpec]:
    cfg.work.mkdir(exist_ok=True, parents=True)
    scans = []
    with ZipFile(download_reference(cfg.url, cfg.work)) as archive:
        pairs = select_pairs(archive.namelist())
        for mouse, prefix in sorted(pairs.items())[:cfg.count]:
            folder = cfg.work / mouse
            folder.mkdir(exist_ok=True)
            for name in ("CT140.hdr", "CT140.img", "Bed.hdr", "Bed.img",
                         "Organ1.hdr", "Organ1.img", "Organ1.cls"):
                member = prefix.rsplit("/", 1)[0] + "/" + name
                path = folder / name
                if not path.exists() or path.stat().st_size != archive.getinfo(member).file_size:
                    with archive.open(member) as source, path.open("wb") as target:
                        shutil.copyfileobj(source, target)
            scans.append(ScanSpec(mouse=mouse, group="Rosenhain", path=folder / "CT140.hdr",
                                  bed=folder / "Bed.hdr"))
    return scans


def label_table(path: Path) -> np.ndarray:
    """Les indices Organ1 changent selon l'acquisition."""
    fields = dict(line.split("=", 1) for line in path.read_text().splitlines() if "=" in line)
    table = np.zeros(256, dtype=np.uint8)
    for index, name in zip(fields["ClassIndices"].split("|"), fields["ClassNames"].split("|"), strict=True):
        name = name.strip().lower().removesuffix("s")
        if name in ORGANS:
            table[int(index)] = ORGANS.index(name)
    if not table.any():
        raise ValueError(f"Classes non reconnues dans {path}")
    return table


def ball(radius: float) -> np.ndarray:
    n = int(np.ceil(radius))
    xyz = np.ogrid[-n:n+1, -n:n+1, -n:n+1]
    return sum(axis**2 for axis in xyz) <= radius**2 + 1e-8


def clean_masks(labels: np.ndarray, cfg: Study) -> dict[str, np.ndarray]:
    opened = np.zeros_like(labels)
    eroded = np.zeros_like(labels)
    kernel = ball(cfg.opening_mm / cfg.spacing_mm)
    inner = ball(cfg.erosion_mm / cfg.spacing_mm)
    for i, organ in enumerate(ORGANS[1:], 1):
        components, _ = ndi.label(ndi.binary_opening(labels == i, structure=kernel))
        keep = np.bincount(components.ravel()) * cfg.spacing_mm**3 >= cfg.min_mm3[organ]
        keep[0] = False
        mask = keep[components]
        opened[mask] = i
        eroded[ndi.binary_erosion(mask, structure=inner)] = i
    return {"opened": opened, "eroded": eroded, "border": opened - eroded}


def prepare(cfg: Study) -> Path:
    from src.inference import segment_scan
    from src.model import download_checkpoint, load_model

    local = select_local(cfg)
    scans = reference_scans(cfg) + local
    cache = cfg.work / cfg.run.name
    crop = StudyConfig(scans=scans, cache=cache, spacing_mm=cfg.spacing_mm,
                       opening_mm=cfg.body_opening_mm, body_threshold=cfg.body_threshold)
    expected = json.loads(Path("configs/body_crops.json").read_text())
    auto = load_config()
    model = None
    signature = sha256(auto.model_dump_json().encode()).hexdigest()[:16]
    seg_dir = cfg.output / "automice" / signature
    for scan in scans:
        name = scan.mouse
        if (cache / f"{name}.ready").exists():
            continue
        _, body, meta = prepare_scan(scan, crop)
        if name in expected and [meta["crop_start"], meta["crop_stop"]] != expected[name]:
            print(name, "Crop différent du rapport, vérifier le centrage.")
        if scan.bed:
            source = scan.path.with_name("Organ1.hdr")
        else:
            source = seg_dir / (scan.path.name.split(".nii")[0] + "_seg.nii.gz")
            if not source.exists():
                if model is None:
                    model, report = load_model(download_checkpoint(auto.model), auto.model, auto.inference.device)
                segment_scan(scan.path, seg_dir, model, auto, report)
        affine = np.array(meta["affine"])
        aligned = resample_from_to(nib.load(source), (body.shape, affine), order=0)
        labels = np.asarray(aligned.dataobj, dtype=np.uint8)
        if scan.bed:
            labels = label_table(source.with_suffix(".cls"))[labels]
        masks = clean_masks(np.where(body, labels, 0), cfg)
        if not masks["opened"].any():
            raise ValueError(f"{name} sans organe après projection.")
        for kind, mask in masks.items():
            nib.save(nib.Nifti1Image(mask, affine), cache / f"{name}_{kind}.nii.gz")
        (cache / f"{name}.ready").touch()
        counts = np.bincount(masks["opened"].ravel(), minlength=8)[1:]
        volumes = (counts * cfg.spacing_mm**3).round(1).tolist()
        print(name, body.shape, "volumes ouverts en mm³", dict(zip(ORGANS[1:], volumes)))
    (cache / "mice.json").write_text(json.dumps([s.mouse for s in scans]))
    return cache


def review(cache: Path, cfg: Study) -> None:
    from IPython.display import display
    import ipywidgets as widgets
    from src.visualization import view_segmentation

    settings = load_config().visualization.model_copy(update={"hu_window": cfg.window})

    @widgets.interact(mouse=json.loads((cache / "mice.json").read_text()), mask=list(MASKS))
    def inspect(mouse: str, mask: str) -> None:
        display(view_segmentation(cache / f"{mouse}.nii.gz", cache / f"{mouse}_{mask}.nii.gz", settings))
