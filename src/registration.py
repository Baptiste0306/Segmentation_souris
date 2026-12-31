"""Cohorte, cache AutoMICE et recalages indépendants vers une référence."""
from hashlib import sha256
import json
from pathlib import Path

import nibabel as nib
from nibabel.spaces import vox2out_vox
import numpy as np
from pydantic import Field, PositiveFloat, PositiveInt, model_validator
import yaml

from src.config import Settings, load_config
from src.rigid import organ_masks, project, register
from src.study import ORGANS


class Registration(Settings):
    input_dir: Path
    output: Path
    reference: str
    scans: dict[str, Path] = Field(min_length=2)
    weights: dict[str, float]
    spacing_mm: PositiveFloat
    steps: list[tuple[PositiveFloat, PositiveFloat]] = Field(min_length=1)
    max_sweeps: PositiveInt

    @model_validator(mode="after")
    def validate_study(self) -> "Registration":
        if self.reference not in self.scans or len(set(self.scans.values())) != len(self.scans):
            raise ValueError("Référence absente ou CT dupliqué.")
        if self.weights.keys() - set(ORGANS[1:]):
            raise ValueError(f"Organes autorisés : {ORGANS[1:]}")
        values = np.array(list(self.weights.values()))
        if not np.isfinite(values).all() or (values < 0).any() or not (values > 0).any():
            raise ValueError("Poids finis et positifs ou nuls, dont au moins un strictement positif.")
        return self

    def ct(self, mouse: str) -> Path:
        return self.input_dir / self.scans[mouse]


def load_registration(path: str = "configs/rigid_registration.yaml") -> Registration:
    """Lit aussi les modifications de poids faites entre deux essais."""
    return Registration.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def signature(path: Path) -> tuple:
    info = path.stat()
    return str(path), info.st_size, info.st_mtime_ns


def cache_key(*values: object) -> str:
    return sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()[:16]


def segment_cohort(cfg: Registration) -> dict[str, Path]:
    """Charge AutoMICE seulement si une segmentation manque sur Drive."""
    auto = load_config()
    sources = {m: signature(cfg.ct(m)) for m in cfg.scans}
    masks = {}
    model = None
    for mouse, source in sources.items():
        key = cache_key(source, auto.model_dump(mode="json", exclude={"drive", "visualization"}))
        folder = cfg.output / "automice" / mouse / key
        path = folder / (cfg.ct(mouse).name.split(".nii")[0] + "_seg.nii.gz")
        if not path.exists():
            from src.inference import segment_scan
            from src.model import download_checkpoint, load_model

            if model is None:
                model, report = load_model(download_checkpoint(auto.model), auto.model, auto.inference.device)
            print(f"AutoMICE · {mouse}")
            segment_scan(cfg.ct(mouse), folder, model, auto, report)
        masks[mouse] = path
    return masks


def filter_organs(cfg: Registration, raw_masks: dict[str, Path]) -> dict[str, Path]:
    """Conserve les labels AutoMICE uniquement à l'intérieur du corps."""
    from src.benchmark_data import load_benchmark
    from src.preprocessing.body import body_mask
    from src.preprocessing.crop import resample_ct

    benchmark = load_benchmark()
    filtered = {}
    for mouse, path in raw_masks.items():
        key = cache_key(signature(path), benchmark.spacing_mm, benchmark.body_mask.model_dump())
        target = path.parent / f"organs_in_body_{key}.nii.gz"
        filtered[mouse] = target
        if target.exists():
            continue
        ct = resample_ct(cfg.ct(mouse), benchmark.spacing_mm)
        body = body_mask(ct.get_fdata(dtype=np.float32), benchmark.body_mask)
        raw = nib.load(path)
        # Seul le masque corporel est reprojeté, les labels restent sur le CT natif.
        inside = project(body, ct.affine, (raw.shape, raw.affine), np.eye(4))
        labels = np.asarray(raw.dataobj, dtype=np.uint8)
        kept = labels * inside
        removed = np.bincount(labels[inside == 0], minlength=len(ORGANS))
        counts = ", ".join(f"{n}={v}" for n, v in zip(ORGANS[1:], removed[1:]) if v)
        print(f"{mouse} · voxels retirés hors corps : {counts or 'aucun'}")
        temp = target.with_suffix(".tmp.nii.gz")
        nib.save(nib.Nifti1Image(kept, raw.affine, raw.header), temp)
        temp.replace(target)
    return filtered


def reference_grid(cfg: Registration) -> tuple:
    """Grille isotrope RAS couvrant le CT de référence."""
    image = nib.load(cfg.ct(cfg.reference))
    return vox2out_vox((image.shape, image.affine), (cfg.spacing_mm,) * 3)


def on_grid(path: Path, grid: tuple, transform: np.ndarray, *, ct: bool = False) -> np.ndarray:
    image = nib.load(path)
    if image.header.get_xyzt_units()[0] not in ("mm", "unknown"):
        raise ValueError(f"Coordonnées en mm requises : {path}")
    return project(np.asarray(image.dataobj), image.affine, grid, transform, ct=ct)


def register_cohort(cfg: Registration, masks: dict[str, Path]) -> dict[str, dict]:
    """Réutilise chaque paire déjà calculée pour ces masques et ces paramètres."""
    grid = reference_grid(cfg)
    options = cfg.model_dump(mode="json", exclude={"input_dir", "output", "scans"})
    results = {}
    fixed = None
    for mouse in cfg.scans:
        if mouse == cfg.reference:
            continue
        key = cache_key("rigid-v1", options, signature(masks[cfg.reference]), signature(masks[mouse]))
        path = cfg.output / "transforms" / f"{mouse}_to_{cfg.reference}_{key}.json"
        if path.exists():
            results[mouse] = json.loads(path.read_text())
            continue
        print(f"Recalage · {mouse} vers {cfg.reference}", flush=True)
        if fixed is None:
            fixed = organ_masks(on_grid(masks[cfg.reference], grid, np.eye(4)))
        moving = organ_masks(on_grid(masks[mouse], grid, np.eye(4)))
        result = register(fixed, moving, grid[1], cfg.weights, cfg.steps, cfg.max_sweeps)
        result.update(mobile=mouse, settings=options, convention="mobile_to_reference_RAS_mm")
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(result, indent=2))
        temp.replace(path)
        results[mouse] = result
    return results
