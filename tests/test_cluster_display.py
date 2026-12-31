"""Le filtre d'affichage conserve les labels et travaille en 3D."""
import numpy as np

from src.benchmark_data import load_benchmark
from src.benchmark_viewer import draw_cluster_contours, filter_small_clusters


def test_filters_components_separately_and_preserves_input() -> None:
    labels = np.full((10, 10, 10), 4, dtype=np.uint16)
    labels[1:4, 1:4, 1:4] = 1  # 27 voxels, conservés.
    labels[8, 8, 8] = 1  # Même label, composante isolée supprimée.
    labels[5:7, 1:3, 1:4] = 2  # 12 voxels, conservés.
    labels[6:9, 6:9, 1] = 3  # 9 voxels, supprimés.
    before = labels.copy()
    # Seuil = 1000 / 5 / 20 = 10 voxels.
    result = filter_small_clusters(labels, 5, .05)
    assert (result == 1).sum() == 27
    assert (result == 2).sum() == 12
    assert not (result == 3).any()
    assert result[8, 8, 8] == 0
    np.testing.assert_array_equal(labels, before)
    np.testing.assert_array_equal(filter_small_clusters(labels, 5, 0), labels)


def test_filter_keeps_components_at_threshold_in_three_dimensions() -> None:
    labels = np.ones((10, 10, 10), dtype=np.uint16)
    labels[1, 1, :] = 4  # Dix voxels répartis sur dix coupes.
    result = filter_small_clusters(labels, 5, .05)
    assert (result == 4).sum() == 10


def test_display_threshold_does_not_invalidate_embeddings_or_centers() -> None:
    from src.clustering import result_folder
    cfg = load_benchmark()
    embeddings = cfg.run
    centers = result_folder(cfg, 'dinov3', '25SSC15', 'multi', 50)
    cfg.display_min_cluster_fraction = .1
    assert cfg.run == embeddings
    assert result_folder(cfg, 'dinov3', '25SSC15', 'multi', 50) == centers


def test_cluster_contours_follow_label_boundary() -> None:
    from matplotlib.figure import Figure
    from matplotlib.colors import ListedColormap
    labels = np.ones((8, 8), dtype=np.uint16)
    labels[:, 4:] = 2
    fig = Figure()
    axis = fig.subplots()
    draw_cluster_contours(axis, labels, ListedColormap(['red', 'blue']))
    assert len(axis.collections) == 4  # Deux labels, liseré noir et contour coloré.
    for contour in axis.collections:
        vertices = contour.get_paths()[0].vertices
        np.testing.assert_allclose(vertices[:, 0], 3.5)
    fig.clear()
