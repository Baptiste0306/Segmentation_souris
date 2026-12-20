"""Contrôles des mesures, sans exécuter de modèle."""
import numpy as np
import pytest

from src.domain_shift import StudyConfig, body_mask, sphere_roi


def test_sphere_dimensions_and_bounds() -> None:
    mask = sphere_roi((15, 15, 15), (7, 7, 7), 3)
    assert mask.sum() == 123
    assert mask[7, 7, 7] and not mask[0, 0, 0]
    with pytest.raises(ValueError):
        sphere_roi((15, 15, 15), (15, 7, 7), 3)


def test_body_excludes_provided_support() -> None:
    data = np.full((40, 40, 40), -1000., dtype=np.float32)
    data[8:32, 8:32, 5:35] = 100
    data[:, 3:6, :] = 500
    bed = np.zeros_like(data, dtype=bool)
    bed[:, :7, :] = True
    cfg = StudyConfig(scans=[], spacing_mm=1, opening_mm=2)
    result = body_mask(data, cfg, bed)
    assert result[20, 20, 20]
    assert not result[bed].any()
