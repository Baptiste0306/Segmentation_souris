from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import torch

from src.config import load_config
from src.inference import segment_scan


class ThresholdModel(torch.nn.Module):
    """Prédiction ponctuelle indépendante du contexte, pour tester les fenêtres."""
    def __init__(self) -> None:
        super().__init__()
        self.marker = torch.nn.Parameter(torch.zeros(1))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        foreground = (image - 0.5) * 2
        return torch.cat([-foreground, foreground, *[torch.full_like(image, -10)] * 6], dim=1)


def test_cpu_sliding_window_and_original_grid_output(tmp_path: Path) -> None:
    config = load_config()
    config.inference.device = "cpu"
    config.inference.roi_size = (64, 64, 64)
    data = np.full((71, 9, 11), -1000, dtype=np.float32)
    data[35:, :, :] = 5000
    image = nib.Nifti1Image(data, np.diag([0.2, 0.2, 0.2, 1]))
    image.header.set_xyzt_units("mm")
    scan = tmp_path / "scan.nii.gz"
    nib.save(image, scan)
    report = segment_scan(scan, tmp_path / "results", ThresholdModel(), config, {"contrast_status": "unconfirmed"})
    labels = np.asarray(nib.load(report["segmentation"]).dataobj)
    np.testing.assert_array_equal(labels, (data > 2000).astype(np.uint8))
    assert report["metrics"]["inference_seconds"] > 0
    assert report["metrics"]["gpu_peak_allocated_mib"] is None
    assert len(report["labels"]) == 8
    assert (tmp_path / "results/scan_seg.json").exists()
    with pytest.raises(FileExistsError):
        segment_scan(scan, tmp_path / "results", ThresholdModel(), config, {})
