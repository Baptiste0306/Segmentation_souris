"""Export PNG du CT, du masque et de l'entrée masquée, sans inférence GPU."""
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np


def draw_slice(axis: plt.Axes, data: np.ndarray, mask: np.ndarray,
               spacing: tuple[float, float], window: tuple[float, float], outline: bool,
               color: str = '#00ffff') -> None:
    """Même fenêtre et même échelle physique pour chaque comparaison."""
    extent = (0, data.shape[0]*spacing[0], 0, data.shape[1]*spacing[1])
    axis.imshow(data.T, cmap='gray', origin='lower', extent=extent,
                vmin=window[0], vmax=window[1], interpolation='nearest')
    if outline and mask.any() and not mask.all():
        axis.contour(mask.T, levels=[.5], colors=[color], linewidths=.7,
                     origin='lower', extent=extent)
    axis.set_aspect('equal')
    axis.tick_params(labelsize=7)


def save_preprocessing_pngs(cache: Path, mouse: str, output: Path,
                           window: tuple[float, float]) -> list[Path]:
    """Sauvegarde les trois plans et douze coupes axiales du résultat réel."""
    image = nib.load(cache / f'{mouse}.nii.gz')
    mask_image = nib.load(cache / f'{mouse}_body.nii.gz')
    if image.shape != mask_image.shape or not np.allclose(image.affine, mask_image.affine):
        raise ValueError('Le CT et le masque doivent être sur la même grille.')
    data = image.get_fdata(dtype=np.float32)
    mask = np.asarray(mask_image.dataobj) > 0
    xyz = np.argwhere(mask)
    if not len(xyz):
        raise ValueError('Masque vide, impossible de produire les coupes de contrôle.')
    center = (xyz.min(0) + xyz.max(0)) // 2
    spacing = nib.affines.voxel_sizes(image.affine)
    output.mkdir(parents=True, exist_ok=True)
    paths = [output / f'{mouse}_preprocessing.png', output / f'{mouse}_axial.png']
    fig, axes = plt.subplots(3, 3, figsize=(12, 14),
                             gridspec_kw={'height_ratios': [1, 2.5, 2.5]})
    for row, axis in enumerate((2, 0, 1)):
        position = int(center[axis])
        ct = np.take(data, position, axis=axis)
        body = np.take(mask, position, axis=axis)
        scale = tuple(np.delete(spacing, axis))
        for col in range(3):
            shown = np.where(body, ct, -1000) if col == 2 else ct
            draw_slice(axes[row,col], shown, body, scale, window, outline=col == 1)
            if row == 0:
                axes[row,col].set_title(('CT avant masque', 'Contour du masque', 'CT masqué')[col])
        axes[row,0].set_ylabel(f'{("Axial", "Sagittal", "Coronal")[row]} · indice {position}\nmm')
    fig.suptitle(f'{mouse} · fenêtre {window[0]:g} à {window[1]:g} · cyan = limite du masque')
    fig.tight_layout()
    fig.savefig(paths[0], dpi=160)
    plt.close(fig)

    positions = np.rint(np.linspace(xyz[:,2].min(), xyz[:,2].max(), 12)).astype(int)
    fig, axes = plt.subplots(3, 4, figsize=(13, 10))
    for axis, z in zip(axes.flat, positions):
        draw_slice(axis, data[:,:,z], mask[:,:,z], tuple(spacing[:2]), window, outline=True)
        axis.set_title(f'Z = {z}', fontsize=10)
    fig.suptitle(f'{mouse} · 12 coupes axiales · contour cyan du masque')
    fig.tight_layout()
    fig.savefig(paths[1], dpi=160)
    plt.close(fig)
    return paths
