"""Comparaison descriptive des CT, indépendante du pipeline AutoMICE."""
from pathlib import Path
import argparse
import csv
import json

import matplotlib.pyplot as plt
import nibabel as nib
from nibabel.processing import resample_from_to, resample_to_output
import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy import ndimage as ndi
import yaml


class ScanSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mouse: str
    group: str
    path: Path
    bed: Path | None = None
    # Centres XYZ sur la grille recadrée, déterminés sur les planches de contrôle.
    rois: dict[str, tuple[int, int, int]] = Field(default_factory=dict)
    landmarks: dict[str, int] = Field(default_factory=dict)


class StudyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    spacing_mm: float = Field(default=0.2, gt=0)
    body_threshold: float = -400
    opening_mm: float = Field(default=1.2, gt=0)
    roi_radius_mm: float = Field(default=0.6, gt=0)
    tissue_radius_mm: dict[str, float] = Field(default_factory=dict)
    window: tuple[float, float] = (-300, 500)
    output: Path = Path("reports/domain_shift")
    cache: Path = Path(".cache/domain_shift/prepared")
    scans: list[ScanSpec]


def load_study(path: Path) -> StudyConfig:
    return StudyConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def largest_component(mask: np.ndarray) -> np.ndarray:
    labels, count = ndi.label(mask)
    if not count:
        raise ValueError("Aucun corps détecté.")
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == sizes.argmax()


def body_mask(data: np.ndarray, cfg: StudyConfig, bed: np.ndarray | None = None) -> np.ndarray:
    """Écarte les objets fins, conserve le corps et remplit les poumons."""
    candidate = data > cfg.body_threshold
    if bed is None:
        # Le berceau 23S est fixe tout le long du champ, contrairement à l'animal.
        stationary = np.mean(candidate, axis=2) > 0.85
        stationary = ndi.binary_dilation(stationary, iterations=1)
        candidate &= ~stationary[:, :, None]
    if bed is not None:
        candidate &= ~bed
    radius = max(1, round(cfg.opening_mm / cfg.spacing_mm))
    core = largest_component(ndi.binary_opening(candidate, iterations=radius))
    mask = core
    for z in range(data.shape[2]):
        mask[:, :, z] = ndi.binary_fill_holes(mask[:, :, z])
    if bed is not None:
        mask &= ~bed
    return largest_component(mask)


def prepare_scan(scan: ScanSpec, cfg: StudyConfig) -> tuple[np.ndarray, np.ndarray, dict]:
    """Rééchantillonne les valeurs natives, puis recadre sans changer leur échelle."""
    cfg.cache.mkdir(parents=True, exist_ok=True)
    image = nib.load(scan.path)
    source = nib.Nifti1Image(image.get_fdata(dtype=np.float32), image.affine)
    resampled = resample_to_output(source, voxel_sizes=(cfg.spacing_mm,) * 3, order=1, cval=-1000)
    data = resampled.get_fdata(dtype=np.float32)
    bed = None
    if scan.bed:
        # Bed est une partition : 1 = animal, 2/3 = support. Contrôlé avec Organ1.
        labels = np.asarray(resample_from_to(nib.load(scan.bed), resampled, order=0, cval=0).dataobj)
        bed = labels != 1
    mask = body_mask(data, cfg, bed)
    coordinates = np.where(mask)
    starts = np.array([int(v.min()) for v in coordinates])
    stops = np.array([int(v.max()) + 1 for v in coordinates])
    crop = tuple(slice(a, b) for a, b in zip(starts, stops))
    affine = resampled.affine.copy()
    affine[:3, 3] = nib.affines.apply_affine(affine, starts)
    cropped, cropped_mask = data[crop].copy(), mask[crop].copy()
    # Mesure d'air sur la grille native, hors objets et bords de reconstruction.
    native = source.get_fdata(dtype=np.float32)
    air = native[(native > -1200) & (native < -800)]
    metadata = {
        "mouse": scan.mouse, "group": scan.group, "path": str(scan.path),
        "source_shape": list(image.shape), "source_affine": image.affine.tolist(),
        "source_spacing_mm": nib.affines.voxel_sizes(image.affine).tolist(),
        "source_orientation": list(nib.aff2axcodes(image.affine)),
        "spacing_mm": cfg.spacing_mm, "shape": list(cropped.shape),
        "crop_start": starts.tolist(), "crop_stop": stops.tolist(), "affine": affine.tolist(),
        "air_median_truncated": float(np.median(air)) if air.size else None,
        "body_volume_mm3": float(cropped_mask.sum() * cfg.spacing_mm**3),
        "support_method": "Bed classe 1 + ouverture" if scan.bed else "objets fixes sur >85% de Z + ouverture",
    }
    nib.save(nib.Nifti1Image(cropped, affine), cfg.cache / f"{scan.mouse}.nii.gz")
    nib.save(nib.Nifti1Image(cropped_mask.astype(np.uint8), affine), cfg.cache / f"{scan.mouse}_body.nii.gz")
    (cfg.cache / f"{scan.mouse}.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return cropped, cropped_mask, metadata


def load_prepared(scan: ScanSpec, cfg: StudyConfig) -> tuple[np.ndarray, np.ndarray]:
    data = nib.load(cfg.cache / f"{scan.mouse}.nii.gz").get_fdata(dtype=np.float32)
    mask = np.asarray(nib.load(cfg.cache / f"{scan.mouse}_body.nii.gz").dataobj) > 0
    return data, mask


def plot_review(scan: ScanSpec, data: np.ndarray, mask: np.ndarray, cfg: StudyConfig) -> None:
    """Planche axiale indexée pour choisir les mêmes régions anatomiques."""
    cfg.output.mkdir(parents=True, exist_ok=True)
    indices = np.linspace(0.1, 0.9, 15) * (data.shape[2] - 1)
    fig, axes = plt.subplots(3, 5, figsize=(16, 11))
    for ax, z in zip(axes.ravel(), indices.astype(int)):
        ax.imshow(data[:, :, z].T, origin="lower", cmap="gray", vmin=cfg.window[0], vmax=cfg.window[1])
        if mask[:, :, z].any():
            ax.contour(mask[:, :, z].T, levels=[0.5], colors=["lime"], linewidths=0.5)
        ax.set_title(f"{scan.mouse} z={z}")
        ax.grid(alpha=0.25)
    fig.suptitle("Grille 0,2 mm — contour du corps — valeurs natives, fenêtre commune")
    fig.tight_layout()
    fig.savefig(cfg.output / f"review_{scan.mouse}.png", dpi=130)
    plt.close(fig)


def sphere_roi(shape: tuple[int, ...], center: tuple[int, int, int], radius: float) -> np.ndarray:
    if any(v < 0 or v >= n for v, n in zip(center, shape)):
        raise ValueError(f"ROI hors volume : {center}, {shape}")
    axes = np.ogrid[tuple(slice(n) for n in shape)]
    return sum((axis - c)**2 for axis, c in zip(axes, center)) <= radius**2 + 1e-8


def measure_rois(scan: ScanSpec, data: np.ndarray, mask: np.ndarray, cfg: StudyConfig) -> tuple[list[dict], dict[str, np.ndarray]]:
    """Statistiques de ROI spatiales, sans sélection sur leur intensité."""
    smooth = ndi.gaussian_filter(data, sigma=1)
    residual = data - smooth
    gradient = np.sqrt(sum(g**2 for g in np.gradient(smooth, cfg.spacing_mm)))
    rows, samples = [], {}
    for tissue, center in scan.rois.items():
        radius = cfg.tissue_radius_mm.get(tissue, cfg.roi_radius_mm)
        roi = sphere_roi(data.shape, center, radius / cfg.spacing_mm)
        coverage = float(mask[roi].mean())
        if coverage < 0.95:
            raise ValueError(f"{scan.mouse}/{tissue} : ROI hors corps ({coverage:.1%}).")
        values = data[roi]
        samples[tissue] = values
        # Le résidu contient aussi de la texture : indicateur de bruit, pas sigma physique.
        highpass = residual[roi]
        rows.append({"mouse": scan.mouse, "group": scan.group, "tissue": tissue,
                     "n": int(values.size), "median": float(np.median(values)),
                     "mean": float(values.mean()), "sd": float(values.std(ddof=1)),
                     "p10": float(np.percentile(values, 10)), "p90": float(np.percentile(values, 90)),
                     "residual_mad": float(1.4826 * np.median(np.abs(highpass - np.median(highpass)))),
                     "gradient_median": float(np.median(gradient[roi])), "coverage": coverage})
    return rows, samples


def plot_roi_review(scan: ScanSpec, data: np.ndarray, cfg: StudyConfig) -> None:
    fig, axes = plt.subplots(1, len(scan.rois), figsize=(15, 5), squeeze=False)
    for ax, (tissue, center) in zip(axes.ravel(), scan.rois.items()):
        x, y, z = center
        ax.imshow(data[:, :, z].T, origin="lower", cmap="gray", vmin=-300, vmax=500)
        radius = cfg.tissue_radius_mm.get(tissue, cfg.roi_radius_mm)
        ax.add_patch(plt.Circle((x, y), radius / cfg.spacing_mm, fill=False, color="red"))
        ax.set_title(f"{scan.mouse} {tissue}\nXYZ {center}")
        ax.set_xlim(max(0, x-35), min(data.shape[0], x+35))
        ax.set_ylim(max(0, y-35), min(data.shape[1], y+35))
    fig.tight_layout()
    fig.savefig(cfg.output / f"rois_{scan.mouse}.png", dpi=140)
    plt.close(fig)


def plot_anatomy(scans: list[ScanSpec], cfg: StudyConfig) -> None:
    """Coupes du foie et du thorax, avec taille physique et fenêtre communes."""
    for name in ("thorax", "liver"):
        fig, axes = plt.subplots(5, 6, figsize=(22, 18))
        for row, scan in enumerate(scans):
            data, mask = load_prepared(scan, cfg)
            z = scan.landmarks[name]
            coords = np.where(mask[:, :, z])
            x, y = (int(np.median(v)) for v in coords)
            if name == "liver":
                x, y, z = scan.rois["foie"]
            # Conserver la texture pulmonaire même si l'ouverture coupe une côte fine.
            display = np.where(mask | (data < cfg.body_threshold), data, -1000)
            planes = [display[:, :, z].T, display[x, :, :].T, display[:, y, :].T]
            pair, base = row % 5, (row // 5) * 3
            for col, (ax, plane) in enumerate(zip(axes[pair, base:base+3], planes)):
                ax.imshow(plane, origin="lower", cmap="gray", vmin=cfg.window[0], vmax=cfg.window[1],
                          extent=(0, plane.shape[1]*cfg.spacing_mm, 0, plane.shape[0]*cfg.spacing_mm))
                ax.set_title(f"{scan.group} {scan.mouse} — {['axiale','sagittale','coronale'][col]}")
                ax.set_xlabel("mm")
                if col == 0:
                    ax.set_xlim(0, 40)
                    ax.set_ylim(0, 35)
                else:
                    ax.set_xlim(0, 40)
                    ax.set_ylim(0, 110)
        fig.tight_layout()
        fig.savefig(cfg.output / f"anatomie_{name}.png", dpi=120)
        plt.close(fig)


def plot_distributions(rows: list[dict], samples: dict[str, dict[str, np.ndarray]], cfg: StudyConfig) -> None:
    """Chaque souris a le même poids ; les voxels ne sont pas des sujets indépendants."""
    colors = {"Rosenhain": "tab:blue", "23S": "tab:orange"}
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for column, tissue in enumerate(("muscle", "graisse", "foie", "os")):
        for group, color in colors.items():
            mice = [s for s in cfg.scans if s.group == group]
            medians = [r["median"] for r in rows if r["group"] == group and r["tissue"] == tissue]
            x = 0 if group == "Rosenhain" else 1
            axes[0, column].scatter(x + np.linspace(-0.1, 0.1, len(medians)), medians, color=color, label=group)
            for scan in mice:
                values = np.sort(samples[scan.mouse][tissue])
                axes[1, column].plot(values, np.arange(1, len(values)+1)/len(values), color=color, alpha=0.6)
        axes[0, column].set_xticks([0, 1], ["Rosenhain", "23S"])
        axes[0, column].set_title(tissue + " — médiane de chaque souris")
        axes[0, column].set_ylabel("Intensité native")
        axes[1, column].set_xlabel("Intensité native")
        axes[1, column].set_ylabel("Distribution cumulée (une courbe/souris)")
        for ax in axes[:, column]:
            ax.grid(alpha=0.2)
    fig.suptitle("ROI anatomiques manuelles — aucune normalisation des valeurs — n=5 par groupe")
    fig.tight_layout()
    fig.savefig(cfg.output / "distributions.png", dpi=150)
    plt.close(fig)


def image_quality(rows: list[dict], cfg: StudyConfig) -> list[dict]:
    results = []
    for scan in cfg.scans:
        tissues = {r["tissue"]: r for r in rows if r["mouse"] == scan.mouse}
        muscle, fat = tissues["muscle"], tissues["graisse"]
        contrast = muscle["median"] - fat["median"]
        pooled = np.sqrt((muscle["sd"]**2 + fat["sd"]**2) / 2)
        results.append({"mouse": scan.mouse, "group": scan.group,
                        "muscle_fat_contrast": contrast, "muscle_fat_cnr_proxy": float(contrast / pooled),
                        "liver_sd": tissues["foie"]["sd"], "liver_residual_mad": tissues["foie"]["residual_mad"],
                        "bone_gradient_proxy": tissues["os"]["gradient_median"]})
    fig, axes = plt.subplots(1, 4, figsize=(16, 5))
    keys = ["liver_sd", "liver_residual_mad", "muscle_fat_contrast", "bone_gradient_proxy"]
    titles = ["Écart-type dans le foie", "Texture/bruit résiduel du foie (MAD)",
              "Contraste muscle − graisse", "Gradient osseux (intensité/mm)\nProxy, pas une mesure de résolution"]
    for ax, key, title in zip(axes, keys, titles):
        for x, group in enumerate(("Rosenhain", "23S")):
            values = [r[key] for r in results if r["group"] == group]
            ax.scatter(x + np.linspace(-0.1, 0.1, len(values)), values, color=["tab:blue", "tab:orange"][x])
        ax.set_xticks([0, 1], ["Rosenhain", "23S"])
        ax.set_title(title)
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(cfg.output / "qualite_images.png", dpi=150)
    plt.close(fig)
    return results


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_study(cfg: StudyConfig, prepare: bool = False) -> None:
    """Produit figures et mesures ; n'appelle ni modèle ni détecteur."""
    cfg.output.mkdir(parents=True, exist_ok=True)
    rows, samples, metadata = [], {}, []
    for scan in cfg.scans:
        if prepare:
            prepare_scan(scan, cfg)
        data, mask = load_prepared(scan, cfg)
        plot_review(scan, data, mask, cfg)
        plot_roi_review(scan, data, cfg)
        stats, values = measure_rois(scan, data, mask, cfg)
        rows.extend(stats)
        samples[scan.mouse] = values
        metadata.append(json.loads((cfg.cache / f"{scan.mouse}.json").read_text(encoding="utf-8")))
        print(scan.mouse, "mesuré", flush=True)
    write_csv(cfg.output / "tissus.csv", rows)
    write_csv(cfg.output / "qualite.csv", image_quality(rows, cfg))
    plot_distributions(rows, samples, cfg)
    plot_anatomy(cfg.scans, cfg)
    (cfg.output / "acquisitions.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (cfg.output / "study_config.json").write_text(cfg.model_dump_json(indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/domain_shift.yaml"))
    parser.add_argument("--prepare", action="store_true", help="Recalculer les volumes à 0,2 mm et les masques.")
    args = parser.parse_args()
    run_study(load_study(args.config), args.prepare)
