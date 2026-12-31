"""Contrôles du support, des cavités et de l'ordre des traitements."""
import numpy as np
import pytest
from scipy import ndimage as ndi

from src.preprocessing.body import BodyMaskConfig, body_mask, body_bounds, reconstruct_neighbors


def settings() -> BodyMaskConfig:
    return BodyMaskConfig(threshold=-400, erosion_iterations=1, stationary_fraction=.85)


@pytest.mark.parametrize('minimum', [1, 2, 3])
def test_reconstruction_matches_synchronous_full_grid(minimum: int) -> None:
    """Vérifie le calcul optimisé contre la règle appliquée au volume complet."""
    rng = np.random.default_rng(42)
    kernel = ndi.generate_binary_structure(3, 1).astype(np.uint8)
    kernel[1, 1, 1] = 0
    for _ in range(10):
        allowed = rng.random((9, 10, 11)) > .2
        marker = allowed & (rng.random(allowed.shape) > .6)
        marker[:2] = False
        marker[-2:] = False
        expected = marker.copy()
        while True:
            counts = ndi.convolve(expected.astype(np.uint8), kernel, mode='constant', cval=0)
            updated = expected | (allowed & (counts >= minimum))
            if np.array_equal(updated, expected):
                break
            expected = updated
        np.testing.assert_array_equal(reconstruct_neighbors(marker, allowed, minimum), expected)


def test_two_neighbors_block_growth_outside_seed_box() -> None:
    """Deux voisins bloquent aussi la récupération d'une face plane du corps."""
    allowed = np.ones((9, 9, 9), dtype=bool)
    marker = np.zeros_like(allowed)
    marker[3:6, 3:6, 3:6] = True
    assert reconstruct_neighbors(marker, allowed, 1).all()
    for minimum in (2, 3):
        np.testing.assert_array_equal(reconstruct_neighbors(marker, allowed, minimum), marker)


def test_body_excludes_support_and_fills_dark_center() -> None:
    data = np.full((40, 40, 40), -1000, dtype=np.float32)
    data[8:32, 8:32, 5:35] = 100
    data[17:23, 17:23, 12:28] = -1000
    data[2:5, :, :] = 500  # Support fixe, séparé du corps.
    mask = body_mask(data, settings())
    assert mask[20, 20, 20]
    assert not mask[:6].any()
    assert not mask[:, :, :4].any()
    assert body_bounds(mask)[0][0] >= 5


def test_small_components_are_not_filtered_before_erosion(monkeypatch: pytest.MonkeyPatch) -> None:
    data = np.full((40, 40, 40), -1000, dtype=np.float32)
    data[8:32, 8:32, 5:35] = 100
    data[2:4, 2:4, 2:4] = 100
    original = ndi.binary_erosion
    seen = []

    def inspect(mask: np.ndarray, **kwargs: int) -> np.ndarray:
        seen.append(mask.copy())
        return original(mask, **kwargs)

    monkeypatch.setattr(ndi, 'binary_erosion', inspect)
    body_mask(data, settings())
    assert len(seen) == 1
    assert seen[0][2:4, 2:4, 2:4].all()


def test_empty_mask_is_reported() -> None:
    with pytest.raises(ValueError, match='Aucun corps'):
        body_mask(np.full((10, 10, 10), -1000), settings())


def test_body_settings_change_embedding_cache() -> None:
    from src.benchmark_data import load_benchmark
    cfg = load_benchmark()
    previous = cfg.run
    cfg.body_mask.erosion_iterations += 1
    assert cfg.run != previous


def test_stage_export_preserves_mask_and_records_filling() -> None:
    data = np.full((40, 40, 40), -1000, dtype=np.float32)
    data[8:32, 8:32, 5:35] = 100
    data[17:23, 17:23, 12:28] = -1000
    cfg = settings()
    stages = {}
    result = body_mask(data, cfg, lambda name, mask: stages.update({name: mask.copy()}))
    assert list(stages) == ['Seuil', 'Retrait du berceau', 'Érosion', 'Germe principal érodé',
                            'Reconstruction par connexité', 'Remplissage des trous']
    assert not stages['Reconstruction par connexité'][20,20,20]
    assert stages['Remplissage des trous'][20,20,20]
    np.testing.assert_array_equal(result, body_mask(data, cfg))


def test_body_reconstruction_keeps_core_and_rejects_thin_bridge() -> None:
    data = np.full((60, 60, 60), -1000, dtype=np.float32)
    data[15:45, 15:45, 15:45] = 100
    data[45:50, 30, 30] = 100  # Lien fin, supprimé par l'érosion.
    data[50:55, 28:33, 28:33] = 100  # Zone reliée par un seul voxel d'épaisseur.
    data[2:5, 2:5, 2:5] = 100  # Zone isolée, à exclure.
    cfg = settings().model_copy(update={'erosion_iterations':6})
    stages = {}
    result = body_mask(data, cfg, lambda name, mask: stages.update({name:mask.copy()}))
    assert not stages['Érosion'][47,30,30]
    assert not stages['Germe principal érodé'][52,30,30]
    assert not result[47,30,30] and not result[52,30,30]
    assert result[30,30,30]
    assert not result[2:5,2:5,2:5].any()
    reconstruction = stages['Reconstruction par connexité']
    assert not reconstruction[data <= -400].any()
