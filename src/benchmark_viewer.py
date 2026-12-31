"""Deux souris, trois plans et couleurs stables pour chaque segmentation."""
import json

import ipywidgets as widgets
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

from src.benchmark_data import Benchmark
from src.clustering import result_folder


def filter_small_clusters(labels: np.ndarray, k: int, fraction: float) -> np.ndarray:
    """Masque les petites composantes 3D de chaque label, à six voisins."""
    minimum = int(np.ceil(np.count_nonzero(labels) / k * fraction))
    if minimum <= 1:
        return labels.copy()
    result = np.zeros_like(labels)
    for cluster in np.unique(labels):
        if cluster == 0:
            continue
        components, _ = ndi.label(labels == cluster)
        keep = np.bincount(components.ravel()) >= minimum
        keep[0] = False
        result[keep[components]] = cluster
    return result


def draw_cluster_contours(axis: plt.Axes, labels: np.ndarray, cmap: ListedColormap) -> None:
    """Trace chaque frontière en couleur avec un liseré noir pour le contraste."""
    for cluster in np.unique(labels):
        if cluster == 0:
            continue
        region = labels == cluster
        if region.all():
            continue
        axis.contour(region, levels=[.5], colors=['black'], linewidths=2.2)
        axis.contour(region, levels=[.5], colors=[cmap(int(cluster)-1)], linewidths=1)


def view_clusters(cfg: Benchmark) -> widgets.Widget:
    """Affiche les deux souris, avec trois curseurs indépendants par souris."""
    from IPython.display import display

    cache = cfg.run / "prepared"
    mice = json.loads((cache / "mice.json").read_text())
    images = [nib.load(cache / f"{m}.nii.gz").get_fdata(dtype=np.float32) for m in mice]
    sliders = {}
    for i, (mouse, image) in enumerate(zip(mice, images)):
        for axis, center in enumerate(np.array(image.shape) // 2):
            sliders[f"p{i}{axis}"] = widgets.IntSlider(value=center, max=image.shape[axis]-1,
                                                       description=f"{mouse} {'XYZ'[axis]}",
                                                       continuous_update=False)
    controls = {
        "model": widgets.Dropdown(options=cfg.models),
        "view": widgets.Dropdown(options=cfg.views),
        "k": widgets.Dropdown(options=cfg.clusters),
        "method": widgets.Dropdown(options=["kmeans", "potts"]),
        "weight": widgets.Dropdown(options=cfg.lambdas),
        "alpha": widgets.FloatSlider(value=.5, min=0, max=1, step=.05, description="Opacité"),
        "mode": widgets.ToggleButtons(options=["Contours", "Superposition", "CT seul"],
                                       description="Affichage"),
        "filtering": widgets.Checkbox(value=cfg.display_min_cluster_fraction > 0,
                                       description="Filtrer K-Means"),
    }
    # Palette catégorielle, avec la même couleur par identifiant dans les trois plans.
    palette = np.concatenate([plt.get_cmap(name).colors for name in ('tab20', 'tab20b', 'tab20c')])
    colors = palette[np.arange(max(cfg.clusters)) % len(palette)]
    cmap = ListedColormap(colors)
    # Un seul volume par souris en mémoire. Les sliders ne relancent pas le filtre.
    displayed = {}

    def draw(model: str, view: str, k: int, method: str, weight: float, alpha: float,
             filtering: bool, mode: str, **positions: int) -> None:
        fig, axes = plt.subplots(2, 3, figsize=(15, 11))
        for i, mouse in enumerate(mice):
            folder = result_folder(cfg, model, mouse, view, k)
            stem = "kmeans" if method == "kmeans" else f"potts_l{weight:g}_i{cfg.potts_iterations}"
            path = folder / f"{stem}.nii.gz"
            if not path.exists():
                for ax in axes[i]:
                    ax.text(.5, .5, f"{mouse} — résultat absent", ha="center")
                continue
            fraction = cfg.display_min_cluster_fraction if filtering and method == "kmeans" else 0
            key = (path, path.stat().st_mtime_ns, k, fraction)
            if mouse not in displayed or displayed[mouse][0] != key:
                raw = np.asarray(nib.load(path).dataobj)
                labels = filter_small_clusters(raw, k, fraction) if fraction > 0 else raw
                displayed[mouse] = (key, labels)
            labels = displayed[mouse][1]
            for column, axis in enumerate((2, 0, 1)):
                index = positions[f"p{i}{axis}"]
                ct = np.take(images[i], index, axis=axis).T
                seg = np.take(labels, index, axis=axis).T
                ax = axes[i, column]
                ax.imshow(ct, cmap="gray", origin="lower", vmin=cfg.window[0], vmax=cfg.window[1])
                if mode == "Superposition":
                    overlay = np.ma.masked_where(seg == 0, seg-1)
                    ax.imshow(overlay, cmap=cmap, vmin=-.5, vmax=max(cfg.clusters)-.5,
                              origin="lower", interpolation="nearest", alpha=alpha)
                if mode != "CT seul":
                    draw_cluster_contours(ax, seg, cmap)
                ax.set_title(f"{mouse} · {('Axial', 'Sagittal', 'Coronal')[column]} · coupe {index}")
                ax.set_aspect("equal")
        suffix = " · petites composantes masquées" if filtering and method == "kmeans" else ""
        fig.suptitle(f"{model} · {view} · K={k} · {method} · λ={weight:g}{suffix}")
        fig.tight_layout()
        plt.show()
        plt.close(fig)

    output = widgets.interactive_output(draw, {**controls, **sliders})
    viewer = widgets.VBox([widgets.HBox([controls[key] for key in ('model', 'view', 'k')]),
                           widgets.HBox([controls[key] for key in ('method', 'weight', 'filtering')]),
                           widgets.HBox([controls['mode'], controls['alpha']]), *sliders.values(), output])
    display(viewer)
    return viewer
