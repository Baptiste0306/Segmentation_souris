"""Configuration unique, validée à la lecture."""
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PreprocessingConfig(Settings):
    spacing_mm: tuple[float, float, float]
    hu_min: float
    hu_max: float
    normalized_min: float
    normalized_max: float

    @model_validator(mode="after")
    def check_ranges(self) -> "PreprocessingConfig":
        if min(self.spacing_mm) <= 0:
            raise ValueError("L'espacement doit être positif.")
        if self.hu_min >= self.hu_max or self.normalized_min >= self.normalized_max:
            raise ValueError("Les bornes d'intensité sont invalides.")
        return self


class ModelConfig(Settings):
    repo_id: str
    revision: str
    filename: str
    in_channels: int = Field(gt=0)
    out_channels: int = Field(gt=1)
    feature_size: int = Field(gt=0)
    patch_size: Literal[2]
    downsample: Literal["automice_legacy"]
    use_v2: Literal[False]
    use_checkpoint: bool
    drop_rate: float = Field(ge=0, le=1)
    attn_drop_rate: float = Field(ge=0, le=1)
    dropout_path_rate: float = Field(ge=0, le=1)
    contrast_status: Literal["unconfirmed"]


class InferenceConfig(Settings):
    device: Literal["cuda", "cpu"]
    roi_size: tuple[int, int, int]
    overlap: float = Field(ge=0, lt=1)
    blending: Literal["gaussian"]
    sw_batch_size: int = Field(gt=0)
    output_device: Literal["cpu", "cuda"]
    amp: bool

    @model_validator(mode="after")
    def check_roi(self) -> "InferenceConfig":
        if any(size < 64 or size % 32 for size in self.roi_size):
            raise ValueError("Les fenêtres Swin UNETR doivent être multiples de 32 et >= 64.")
        return self


class VisualizationConfig(Settings):
    hu_window: tuple[float, float]
    alpha: float = Field(ge=0, le=1)


class DriveConfig(Settings):
    input_dir: str
    output_dir: str


Bounds = tuple[tuple[int, int], tuple[int, int], tuple[int, int]]


class AnomalyConfig(Settings):
    test_dir: Path
    output_dir: Path
    url: str
    test_crop: Bounds
    reference_margins: Bounds
    seed: int
    overlap: Literal[0.25, 0.5]
    clusters: list[int]
    level: Literal[36, 72, 144, 288, 576]
    k: int
    samples_per_mouse: int = Field(gt=0)
    batch_size: int = Field(gt=0)
    epochs: int = Field(gt=0)
    quantile: float = Field(gt=0, le=1)
    min_count: int = Field(gt=0)

    @model_validator(mode="after")
    def check_clusters(self) -> "AnomalyConfig":
        if self.k not in self.clusters or min(self.clusters) < 2 or max(self.clusters) > self.batch_size:
            raise ValueError("Vérifier K, les candidats et la taille de batch.")
        return self


class Config(Settings):
    anomaly: AnomalyConfig
    preprocessing: PreprocessingConfig
    model: ModelConfig
    inference: InferenceConfig
    visualization: VisualizationConfig
    drive: DriveConfig


def load_config(path: str | Path | None = None) -> Config:
    path = Path(path) if path else Path(__file__).resolve().parents[1] / "configs/default.yaml"
    with path.open(encoding="utf-8") as stream:
        return Config.model_validate(yaml.safe_load(stream))
