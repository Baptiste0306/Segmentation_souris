"""Paramètres de l'étude et identification des caches."""
from hashlib import sha256
from pathlib import Path
from typing import Literal

from pydantic import Field, PositiveInt, model_validator
import yaml

from src.config import Settings, load_config

ORGANS = ("background", "bladder", "lung", "heart", "liver", "intestine", "kidney", "spleen")
MASKS = ("opened", "eroded", "border")
VIEWS = ("axial", "sagittal", "coronal")
MODEL = "facebook/dinov3-vits16-pretrain-lvd1689m"


class Analysis(Settings):
    view: Literal["multi", "axial", "sagittal", "coronal"]
    seed: int
    samples: PositiveInt
    minimum: int = Field(ge=2)
    display_limit: PositiveInt
    pair: tuple[str, str]
    mask: Literal["opened", "eroded", "border"]


class Study(Settings):
    count: int = Field(ge=1, le=20)
    input_dir: Path
    output: Path
    work: Path
    url: str
    spacing_mm: float = Field(gt=0)
    body_threshold: float
    body_opening_mm: float = Field(gt=0)
    opening_mm: float = Field(ge=0)
    erosion_mm: float = Field(gt=0)
    min_mm3: dict[str, float]
    window: tuple[float, float]
    step: PositiveInt
    batch: PositiveInt
    revision: str
    analysis: Analysis

    @model_validator(mode="after")
    def validate_settings(self) -> "Study":
        if set(self.min_mm3) != set(ORGANS[1:]) or min(self.min_mm3.values()) < 0:
            raise ValueError("Un volume minimal positif ou nul par organe est requis.")
        if self.window[0] >= self.window[1] or self.analysis.samples < self.analysis.minimum:
            raise ValueError("Fenêtre ou effectif invalide.")
        return self

    @property
    def run(self) -> Path:
        settings = self.model_dump_json(exclude={"analysis", "batch", "work", "output"})
        key = settings + MODEL + load_config().model_dump_json()
        return self.output / sha256(key.encode()).hexdigest()[:16]


def load_study(path: str = "configs/dino.yaml") -> Study:
    return Study.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
