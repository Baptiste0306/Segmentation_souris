"""Contrôle optionnel des poids officiels présents localement, sans téléchargement."""
import os
from pathlib import Path

import pytest
import torch

from src.config import load_config
from src.model import AutoMICEPatchMerging, load_model


def test_voxel_grouping_matches_checkpoint_training_order() -> None:
    merging = AutoMICEPatchMerging(dim=1, spatial_dims=3)
    merging.norm = torch.nn.Identity()
    merging.reduction = torch.nn.Identity()
    voxels = torch.arange(8, dtype=torch.float32).reshape(1, 2, 2, 2, 1)
    # Ordre de MONAI 1.2 : les doublons font partie du comportement entraîné.
    expected = torch.tensor([0, 4, 2, 1, 5, 2, 1, 7], dtype=torch.float32)
    torch.testing.assert_close(merging(voxels).flatten(), expected)


def test_official_checkpoint_loads_and_runs() -> None:
    checkpoint = os.environ.get("AUTOMICE_CHECKPOINT")
    if not checkpoint:
        pytest.skip("Définir AUTOMICE_CHECKPOINT pour tester les poids officiels locaux.")
    assert Path(checkpoint).is_file()
    with pytest.warns(UserWarning, match="NACT/CECT"):
        model, report = load_model(checkpoint, load_config().model, "cpu")
    assert report["strict_load"]
    assert report["parameter_count"] == 35_072_774
    assert report["metadata"]["epoch"] == 899
    assert isinstance(report["metadata"]["best_acc"], float)
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        with torch.inference_mode():
            logits = model(torch.zeros(1, 1, 64, 64, 64))
        assert logits.shape == (1, 8, 64, 64, 64)
        assert torch.isfinite(logits).all()
    finally:
        torch.set_num_threads(previous_threads)
