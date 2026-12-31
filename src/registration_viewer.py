"""Contrôle des organes et comparaison synchronisée avant/après."""
from functools import lru_cache
from pathlib import Path

import ipywidgets as widgets
from IPython.display import display
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi

from src.config import load_config
from src.registration import Registration, on_grid, reference_grid
from src.rigid import project
from src.study import ORGANS
from src.visualization import NAMES, view_segmentation


def show_organ_volumes(cfg: Registration, masks: dict[str, Path]) -> None:
    """Vérifie les volumes disponibles sur la grille utilisée pour le Dice."""
    grid = reference_grid(cfg)
    print("Volumes filtrés en mm³ sur la grille de recalage (* organe requis)")
    titles = [name + ("*" if cfg.weights.get(key, 0) else "")
              for name, key in zip(NAMES[1:], ORGANS[1:])]
    print(f"{'Souris':<12}" + "".join(f"{name:>12}" for name in titles))
    for mouse, path in masks.items():
        labels = on_grid(path, grid, np.eye(4))
        counts = np.bincount(labels.ravel(), minlength=len(ORGANS))[1:]
        volumes = [f"{n * cfg.spacing_mm**3:.2f}" if n else "absent" for n in counts]
        print(f"{mouse:<12}" + "".join(f"{v:>12}" for v in volumes))


def review_masks(cfg: Registration, masks: dict[str, Path]) -> None:
    """Affiche les organes filtrés par le masque corporel sur le CT natif."""
    @widgets.interact(mouse=list(masks))
    def show(mouse: str) -> None:
        display(view_segmentation(cfg.ct(mouse), masks[mouse], load_config().visualization))


def show_dice(results: dict[str, dict]) -> None:
    """Compare les sept organes et les deux moyennes par souris."""
    names = ORGANS[1:]
    weights = next(iter(results.values()))["settings"]["weights"]
    w = np.array([weights.get(n, 0) for n in names])
    rows = [name + (" *" if weight else "") for name, weight in zip(NAMES[1:], w)]
    rows += ["Objectif pondéré", "Hors optimisation"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    scores = []
    for stage in ("before", "after"):
        columns = []
        for result in results.values():
            values = np.array([result[stage][n] for n in names], dtype=float)
            held_out = values[(w == 0) & np.isfinite(values)]
            columns.append([*values, result["objective_" + stage],
                            held_out.mean() if held_out.size else np.nan])
        scores.append(np.array(columns).T)
    for ax, title, data in zip(axes, ["Avant", "Après", "Gain"], [*scores, scores[1] - scores[0]]):
        gain = title == "Gain"
        ax.imshow(data, cmap="RdBu" if gain else "Blues", vmin=-1 if gain else 0, vmax=1, aspect="auto")
        for (i, j), value in np.ndenumerate(data):
            ax.text(j, i, f"{value:.3f}" if np.isfinite(value) else "N/D", ha="center",
                    va="center", color="white" if abs(value) > 0.6 else "black")
        ax.set_xticks(range(len(results)), results.keys(), rotation=30)
        ax.set_yticks(range(len(rows)), rows)
        ax.set_title(title)
    fig.suptitle("Dice par organe · * utilisé pour le recalage")
    fig.tight_layout()
    plt.show()
    plt.close(fig)


def view_registration(cfg: Registration, masks: dict[str, Path], results: dict[str, dict]) -> None:
    """Les six panneaux utilisent les mêmes positions dans la référence."""
    grid = reference_grid(cfg)
    low, high = load_config().visualization.hu_window

    def scan(mouse: str, transform: np.ndarray) -> np.ndarray:
        data = on_grid(cfg.ct(mouse), grid, transform, ct=True)
        data -= low
        data /= high - low
        return data.clip(0, 1, out=data)

    ref = scan(cfg.reference, np.eye(4))
    labels = on_grid(masks[cfg.reference], grid, np.eye(4))

    @lru_cache(maxsize=1)
    def pair(mouse: str) -> tuple:
        matrix = np.array(results[mouse]["matrix"])
        before = on_grid(masks[mouse], grid, np.eye(4))
        after = project(before, grid[1], grid, matrix)
        return ((scan(mouse, np.eye(4)), before), (scan(mouse, matrix), after))

    sliders = {name: widgets.IntSlider(value=n // 2, max=n - 1, description=name,
                                       continuous_update=False) for name, n in zip("XYZ", grid[0])}
    organs = {NAMES[i]: i for i in np.unique(labels) if i}
    focus = widgets.Dropdown(options={"Volume": 0, **organs}, description="Centrer")

    def recenter(change: dict) -> None:
        label = change["new"]
        xyz = ndi.center_of_mass(labels == label) if label else np.array(grid[0]) // 2
        for slider, pos in zip(sliders.values(), xyz):
            slider.value = round(pos)

    focus.observe(recenter, names="value")
    controls = dict(mouse=widgets.Dropdown(options=list(results), description="Mobile"),
                    mode=widgets.ToggleButtons(options=["Rouge/vert", "Contours", "Fusion"]),
                    alpha=widgets.FloatSlider(value=0.5, max=1, step=0.05, description="Opacité",
                                              continuous_update=False),
                    selected=widgets.SelectMultiple(options=dict(zip(NAMES[1:], range(1, 8))),
                                                    value=tuple(i for i, n in enumerate(ORGANS)
                                                                if cfg.weights.get(n, 0) > 0),
                                                    description="Contours", rows=7))

    def draw(mouse: str, mode: str, alpha: float, selected: tuple, **xyz: int) -> None:
        fig, axes = plt.subplots(2, 3, figsize=(13, 11))
        for row, (ct, mask) in enumerate(pair(mouse)):
            for col, (axis, title) in enumerate([(2, "Axial"), (0, "Sagittal"), (1, "Coronal")]):
                ax = axes[row, col]
                index = xyz["XYZ"[axis]]
                a, b = (np.take(v, index, axis=axis).T for v in (ref, ct))
                if mode == "Rouge/vert":
                    ax.imshow(np.dstack((a, b, np.zeros_like(a))), origin="lower")
                elif mode == "Fusion":
                    ax.imshow((1 - alpha) * a + alpha * b, cmap="gray", vmin=0, vmax=1, origin="lower")
                else:
                    ax.imshow(a, cmap="gray", vmin=0, vmax=1, origin="lower")
                    for volume, color in [(labels, "red"), (mask, "lime")]:
                        plane = np.take(volume, index, axis=axis).T
                        for label in selected:
                            if label in plane:
                                ax.contour(plane == label, levels=[0.5], colors=[color], linewidths=1)
                ax.set_title(f"{('Avant', 'Après')[row]} · {title} · {index}")
                ax.axis("off")
        fig.suptitle(f"Référence {cfg.reference} (rouge) · Mobile {mouse} (vert)" if mode != "Fusion"
                     else f"{cfg.reference} + {mouse} · opacité mobile {alpha:.0%}")
        fig.tight_layout()
        plt.show()
        plt.close(fig)

    output = widgets.interactive_output(draw, {**controls, **sliders})
    display(widgets.VBox([widgets.HBox([controls["mouse"], focus]), controls["mode"],
                          widgets.HBox([controls["selected"], widgets.VBox([*sliders.values(),
                                                                             controls["alpha"]])]), output]))
