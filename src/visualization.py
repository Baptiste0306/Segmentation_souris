"""Inspection interactive des trois plans et légende des sept organes."""
from pathlib import Path

import ipywidgets as widgets
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import nibabel as nib
import numpy as np

from src.config import VisualizationConfig

NAMES = ["Fond", "Vessie", "Poumons", "Cœur", "Foie", "Intestin", "Reins", "Rate"]
COLORS = ["#000000", "#e377c2", "#17becf", "#d62728", "#ff7f0e", "#bcbd22", "#2ca02c", "#9467bd"]


def view_segmentation(scan_path: str | Path, mask_path: str | Path | None,
                      config: VisualizationConfig, *, mask_name: str | None = None) -> widgets.Widget:
    original = nib.load(str(scan_path))
    mask = nib.load(str(mask_path)) if mask_path else nib.Nifti1Image(
        np.zeros(original.shape, dtype=np.uint8), original.affine)
    if original.shape != mask.shape or not np.allclose(original.affine, mask.affine):
        raise ValueError("Le CT et le masque doivent être sur la même grille.")
    # Réorientation RAS pour l'affichage seulement, jamais à l'entrée du modèle.
    original, mask = nib.as_closest_canonical(original), nib.as_closest_canonical(mask)
    image = original.get_fdata(dtype=np.float32)
    labels = np.asarray(mask.dataobj, dtype=np.uint8)
    spacing = nib.affines.voxel_sizes(original.affine)
    cmap = ListedColormap(COLORS)

    def draw(sagittal: int, coronal: int, axial: int) -> None:
        fig, axes = plt.subplots(1, 3, figsize=(16, 7))
        planes = [
            (image[:, :, axial].T, labels[:, :, axial].T, "Axial", spacing[1] / spacing[0], "G → D", "P → A"),
            (image[sagittal, :, :].T, labels[sagittal, :, :].T, "Sagittal", spacing[2] / spacing[1], "P → A", "I → S"),
            (image[:, coronal, :].T, labels[:, coronal, :].T, "Coronal", spacing[2] / spacing[0], "G → D", "I → S"),
        ]
        for axis, (ct, seg, title, aspect, xlabel, ylabel) in zip(axes, planes):
            axis.imshow(ct, cmap="gray", origin="lower", aspect=aspect,
                        vmin=config.hu_window[0], vmax=config.hu_window[1])
            overlay = np.ma.masked_equal(seg, 0)
            axis.imshow(overlay, cmap=cmap,
                        vmin=-0.5, vmax=7.5,
                        origin="lower", aspect=aspect, interpolation="nearest", alpha=config.alpha)
            axis.set(title=title, xlabel=xlabel, ylabel=ylabel)
        if mask_path:
            handles = [Patch(color=COLORS[1], label=mask_name)] if mask_name else [
                Patch(color=COLORS[i], label=NAMES[i]) for i in range(1, 8)]
            fig.legend(handles=handles,
                       loc="lower center", ncol=7)
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        plt.show()
        plt.close(fig)

    sliders = {
        name: widgets.IntSlider(value=size // 2, min=0, max=size - 1,
                                description=name, continuous_update=False)
        for name, size in zip(("sagittal", "coronal", "axial"), image.shape)
    }
    return widgets.VBox([*sliders.values(), widgets.interactive_output(draw, sliders)])
