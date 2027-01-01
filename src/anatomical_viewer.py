"""Inspection des cartes sauvegardées dans les trois plans du CT fixe."""
from functools import lru_cache
from io import BytesIO

from IPython.display import display
import ipywidgets as w
from matplotlib import colormaps
import nibabel as nib
import numpy as np
from PIL import Image

from src.anatomical_anomaly import Anomaly
from src.anatomical_scores import score_file
from src.registration import Registration, on_grid


def png(image: np.ndarray) -> bytes:
    stream = BytesIO()
    Image.fromarray(image).save(stream, format="PNG", compress_level=1)
    return stream.getvalue()


def score_volume(shape: tuple, xyz: np.ndarray, values: np.ndarray, step: int) -> np.ndarray:
    """Affiche chaque centre sur sa cellule, sans interpoler les scores absents."""
    coarse = np.full(tuple((np.array(shape) + step - 1) // step), np.nan, np.float32)
    coarse[tuple((xyz // step).T)] = values
    start = xyz[0] % step
    axes = [np.clip((np.arange(n) - offset + step // 2) // step, 0, size - 1)
            for n, offset, size in zip(shape, start, coarse.shape)]
    return coarse[np.ix_(*axes)]


def view_anomalies(cfg: Registration, study: Anomaly) -> None:
    """Le seuil redessine uniquement les trois superpositions en mémoire."""
    mobiles = [m for m in cfg.scans if m != cfg.reference]
    mouse = w.Dropdown(options=mobiles, description="Souris")
    model = w.Dropdown(options=study.benchmark.models, description="Modèle")
    pooling = w.Dropdown(options=study.pooling_mm, description="Moy. (mm)")
    search = w.Dropdown(options=study.search_mm, description="Zone (mm)")
    threshold = w.FloatSlider(value=study.threshold, min=0, max=2, step=0.001,
                              readout_format=".3f", description="Seuil")
    with np.load(study.root / cfg.reference / "grid.npz") as grid:
        shape = tuple(grid["shape"])
        affine = grid["affine"]
    axes = (2, 0, 1)
    sliders = [w.IntSlider(value=shape[a] // 2, max=shape[a] - 1, description=name,
                           continuous_update=False)
               for a, name in zip(axes, ("Axial", "Sagittal", "Coronal"))]
    panels = [[w.Image(format="png", layout=w.Layout(width="100%", height="320px",
                                                     object_fit="contain")) for _ in range(4)] for _ in axes]
    caption = w.HTML()
    pet_title = w.HTML()
    current = []

    @lru_cache(maxsize=1)
    def images(name: str) -> tuple:
        folder = study.root / name
        ct = nib.load(folder / "ct.nii.gz").get_fdata(dtype=np.float32)
        lo, hi = study.benchmark.window
        gray = (255 * np.clip((ct - lo) / (hi - lo), 0, 1)).astype(np.uint8)
        body = np.asarray(nib.load(folder / "body.nii.gz").dataobj)
        pet_path = cfg.ct(name).with_name(cfg.ct(name).name.replace("_ct.nii", "_pet_static.nii"))
        pet = None
        if pet_path.exists() and pet_path != cfg.ct(name):
            with np.load(folder / "grid.npz") as grid:
                pet = on_grid(pet_path, (shape, affine), grid["matrix"], ct=True)
            top = max(float(np.percentile(pet[body > 0], 99.9)), 1e-8)
            pet = np.clip(pet / top, 0, 1)
        return gray, body, pet

    def overlay(change=None) -> None:
        for row, (ct, scores) in zip(panels, current):
            rgb = np.repeat(ct[:, :, None], 3, axis=2)
            active = scores > threshold.value
            rgb[active] = 0.4 * rgb[active] + [153, 0, 0]
            row[2].value = png(rgb)

    def slices(change=None) -> None:
        ct, _, pet = images(mouse.value)
        current.clear()
        for row, axis, slider in zip(panels, axes, sliders):
            cut = [slice(None)] * 3
            cut[axis] = slider.value
            plane = tuple(cut)
            gray = ct[plane].T[::-1]
            scores = volume[plane].T[::-1]
            current.append((gray, scores))
            row[0].value = png(gray)
            row[1].value = png(colormaps["inferno"](scores / top, bytes=True))
            row[3].value = png(colormaps["magma"](pet[plane].T[::-1], bytes=True)) if pet is not None else b""
        overlay()

    def refresh(change=None) -> None:
        nonlocal volume, top
        _, body, pet = images(mouse.value)
        tracer = "FDG" if "FDG" in cfg.ct(mouse.value).name.upper() else "TEP statique (traceur à confirmer)"
        pet_title.value = tracer if pet is not None else "TEP indisponible"
        with np.load(score_file(study, mouse.value, model.value, pooling.value)) as data:
            values = data[str(search.value)]
            volume = score_volume(shape, data["xyz"], values, study.step)
        volume[body == 0] = np.nan
        valid = values[np.isfinite(values)]
        top = max(float(valid.max()), 0.001) if valid.size else 1.0
        caption.value = (f"Distance cosinus de 0 à {top:.3f} · {len(valid)}/{len(values)} centres comparables"
                         " · transparent hors corps ou sans voisin sain")
        slices()

    volume, top = None, 1.0
    for control in (mouse, model, pooling, search):
        control.observe(refresh, names="value")
    for slider in sliders:
        slider.observe(slices, names="value")
    threshold.observe(overlay, names="value")
    refresh()
    cells = [w.HTML("CT"), w.HTML("Distance cosinus"), w.HTML("Distance > seuil"), pet_title]
    for slider, row in zip(sliders, panels):
        cells.extend([w.VBox([slider, row[0]]), *[w.VBox([w.HTML(slider.description), p]) for p in row[1:]]])
    display(w.VBox([w.HBox([mouse, model]), w.HBox([pooling, search]), threshold, caption,
                    w.GridBox(cells, layout=w.Layout(grid_template_columns="repeat(4, minmax(0, 1fr))"))]))
