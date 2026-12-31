"""Configuration et préparation communes aux deux parcours."""
from hashlib import sha256
import json
from pathlib import Path
import random
import re
from typing import Literal

import numpy as np
from pydantic import Field, PositiveInt
import yaml

from src.data import list_scans
from src.preprocessing.crop import ScanSpec, prepare_scan
from src.preprocessing.body import BodyMaskConfig
from src.study import Study


class Benchmark(Study):
    body_mask: BodyMaskConfig
    crop: tuple[tuple[int, int], tuple[int, int], tuple[int, int]]
    healthy: str
    other: str | None
    seed: int
    models: list[Literal["dinov3", "resnet18"]] = Field(min_length=1)
    views: list[Literal["axial", "sagittal", "coronal", "multi"]] = Field(min_length=1)
    clusters: list[int] = Field(min_length=1)
    lambdas: list[float] = Field(min_length=1)
    potts_iterations: PositiveInt
    kmeans_batch: PositiveInt
    kmeans_iterations: PositiveInt
    display_min_cluster_fraction: float = Field(ge=0, le=1)

    @property
    def run(self) -> Path:
        # Les paramètres du clustering ne doivent pas invalider les embeddings.
        names = {"input_dir", "healthy", "other", "seed", "spacing_mm", "window", "step", "revision", "crop", "body_mask"}
        settings = self.model_dump_json(include=names)
        return self.output / sha256(("benchmark_body_mask_v4" + settings).encode()).hexdigest()[:16]


def load_benchmark(path: str = "configs/segmentation_benchmark.yaml") -> Benchmark:
    """Rassemble les trois blocs puis valide les paramètres du notebook."""
    sections = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    expected = {"common", "clustering", "anatomical_analysis"}
    if not isinstance(sections, dict) or set(sections) != expected:
        raise ValueError("La configuration doit contenir common, clustering et anatomical_analysis.")
    parameters = {}
    for name in ("common", "clustering", "anatomical_analysis"):
        block = sections[name]
        if not isinstance(block, dict):
            raise ValueError(f"Le bloc {name} doit contenir des paramètres.")
        duplicates = parameters.keys() & block.keys()
        if duplicates:
            raise ValueError(f"Paramètres présents dans plusieurs blocs : {sorted(duplicates)}")
        parameters.update(block)
    cfg = Benchmark.model_validate(parameters)
    if min(cfg.clusters) < 2 or min(cfg.lambdas) < 0:
        raise ValueError("K >= 2 et lambda >= 0 requis.")
    if any(start < 0 or stop <= start for start, stop in cfg.crop):
        raise ValueError("Chaque borne de crop doit vérifier 0 <= début < fin.")
    return cfg


def choose_mice(cfg: Benchmark) -> list[ScanSpec]:
    """Une acquisition CT par identifiant, avec priorité aux noms convertis."""
    candidates = {}
    for path in list_scans(cfg.input_dir):
        match = re.match(r"(25SSC\d+)_.*ct\.nii(?:\.gz)?$", path.name, re.I)
        if match:
            candidates.setdefault(match[1].upper(), path)
    if cfg.healthy not in candidates:
        raise FileNotFoundError(f"CT sain absent pour {cfg.healthy}.")
    others = sorted(set(candidates) - {cfg.healthy})
    if not others:
        raise ValueError("Une seconde souris distincte est nécessaire.")
    other = cfg.other or random.Random(cfg.seed).choice(others)
    if other not in others:
        raise ValueError("L'autre souris doit exister et différer de la souris saine.")
    return [ScanSpec(mouse=m, group="25SSC",
                     path=candidates[m]) for m in (cfg.healthy, other)]


def prepare_pair(cfg: Benchmark) -> Path:
    """Sauvegarde les CT et masques corporels dans le même crop commun."""
    scans = choose_mice(cfg)
    cache = cfg.run / "prepared"
    cache.mkdir(parents=True, exist_ok=True)
    for scan in scans:
        stat = scan.path.stat()
        signature = {"path": str(scan.path.resolve()), "size": stat.st_size, "mtime": stat.st_mtime_ns}
        stamp = cache / f"{scan.mouse}.source.json"
        if stamp.exists() and json.loads(stamp.read_text()) != signature:
            raise ValueError("Le CT a changé. Choisir un nouveau output pour recalculer les résultats.")
        if not stamp.exists():
            prepare_scan(scan, cache, cfg.spacing_mm, cfg.crop, cfg.body_mask)
            stamp.write_text(json.dumps(signature))
        print(scan.mouse, scan.path)
    (cache / "mice.json").write_text(json.dumps([s.mouse for s in scans]))
    (cache / "scans.json").write_text(json.dumps([s.model_dump(mode="json") for s in scans]))
    (cfg.run / "settings.json").write_text(cfg.model_dump_json(indent=2), encoding="utf-8")
    return cache


def grid_labels(xyz: np.ndarray, labels: np.ndarray, shape: tuple[int, ...], step: int) -> np.ndarray:
    """Replace les points dans leur grille régulière. Les clusters commencent à un."""
    origin = ((np.array(shape) - 1) % step) // 2
    ijk = (xyz - origin) // step
    result = np.zeros(tuple(ijk.max(0) + 1), dtype=np.uint16)
    result[tuple(ijk.T)] = labels + 1
    return result


def dense_labels(grid: np.ndarray, shape: tuple[int, ...], step: int) -> np.ndarray:
    """Reprojection au plus proche voisin sur tout le crop."""
    origin = ((np.array(shape) - 1) % step) // 2
    axes = [np.clip(np.floor((np.arange(n) - o) / step + .5).astype(int), 0, g-1)
            for n, o, g in zip(shape, origin, grid.shape)]
    return grid[np.ix_(*axes)].astype(np.uint16)


def review_pair(cache: Path, cfg: Benchmark) -> None:
    """Affiche les deux crops dans les trois plans avant extraction."""
    from IPython.display import display
    from src.config import load_config
    from src.visualization import view_segmentation
    settings = load_config().visualization.model_copy(update={"hu_window": cfg.window, "alpha": .3})
    for mouse in json.loads((cache / "mice.json").read_text()):
        print(mouse)
        display(view_segmentation(cache / f"{mouse}.nii.gz", cache / f"{mouse}_body.nii.gz",
                                  settings, mask_name="Corps retenu pour les embeddings"))
