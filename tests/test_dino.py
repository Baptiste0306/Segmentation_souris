from pathlib import Path
from types import SimpleNamespace
import json

import nibabel as nib
import numpy as np
import pytest
import torch

from src.anatomy import clean_masks, label_table
from src.dino import encode_plane, extract_mouse
from src.plots import boxplots, heatmap, pca_figure
from src.statistics import analyze, compare, sample_groups
from src.study import load_study


class PatchIndex(torch.nn.Module):
    """Chaque patch renvoie son indice et ignore les cinq tokens spéciaux."""
    config = SimpleNamespace(num_register_tokens=4)

    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.seen = 0

    def forward(self, pixel_values: torch.Tensor) -> SimpleNamespace:
        b, _, h, w = pixel_values.shape
        self.seen += b
        tokens = torch.arange(-5, h*w//256)[None, :, None].expand(b, -1, 384)
        return SimpleNamespace(last_hidden_state=tokens)


def test_alignment() -> None:
    cfg = load_study()
    cfg.batch = 1
    model = PatchIndex()
    volume = np.zeros((29, 46, 63))
    xyz = np.array([[28, 45, 62], [1, 1, 1], [1, 16, 62]])
    for axis, expected in [(2, [5, 0, 2]), (0, [11, 0, 10]), (1, [7, 0, 6])]:
        tokens = encode_plane(volume, xyz, axis, model, cfg)
        np.testing.assert_array_equal(tokens[:, 0], expected)
    assert model.seen == 7


def test_masks(tmp_path: Path) -> None:
    cfg = load_study()
    path = tmp_path / "Organ1.cls"
    path.write_text("ClassNames=Bone|Kidneys|Liver\nClassIndices=1|3|4")
    assert label_table(path)[[1, 3, 4]].tolist() == [0, 6, 4]
    labels = np.zeros((40, 40, 40), np.uint8)
    labels[3:20, 3:20, 3:20] = 4
    labels[27:34, 27:34, 27:34] = 4
    masks = clean_masks(labels, cfg)
    assert masks["opened"][30, 30, 30] == 0
    assert masks["eroded"][10, 10, 10] == 4
    assert masks["border"].any()
    np.testing.assert_array_equal(masks["opened"], masks["eroded"] + masks["border"])


def test_ratio() -> None:
    groups = {("m", "a"): np.array([[1., 1], [3, 1]]), ("m", "b"): np.array([[5., 1], [7, 1]])}
    rows = compare(groups, {"m": "23S"}, "opened")
    assert rows[0]["ratio"] == pytest.approx(4)
    assert rows[2]["ratio"] == pytest.approx(4)
    assert 0 < rows[1]["ratio"] < np.inf


def test_cached_analysis(tmp_path: Path) -> None:
    cfg = load_study()
    cfg.output = tmp_path
    cfg.run.mkdir()
    mouse = "M01"
    affine = np.diag([.2, .2, .2, 1])
    for suffix in ("", "_body", "_opened", "_eroded", "_border"):
        nib.save(nib.Nifti1Image(np.ones((32, 32, 32), np.uint8), affine), tmp_path / f"{mouse}{suffix}.nii.gz")
    (tmp_path / "M01.json").write_text(json.dumps(dict(group="Rosenhain", affine=affine.tolist())))
    extract_mouse(tmp_path, mouse, PatchIndex(), cfg)
    with np.load(cfg.run / "M01.npz") as data:
        assert data["multi"].shape == (216, 1152)
        np.testing.assert_allclose(data["mm"], data["xyz"] * .2)
        np.testing.assert_array_equal(data["multi"][:, 384:768], data["sagittal"])
    names = ["M01", "M02", "23S1", "23S2"]
    rng = np.random.default_rng(42)
    for i, name in enumerate(names):
        labels = np.repeat([2, 4], [12, 16])
        np.savez(cfg.run / f"{name}.npz", scanner="23S" if i >= 2 else "Rosenhain",
                 opened=labels, eroded=labels, border=labels, multi=rng.normal(size=(28, 1152)))
    (cfg.run / "mice.json").write_text(json.dumps(names))
    cfg.analysis.display_limit = 5
    rows = analyze(cfg)
    assert {r["relation"] for r in rows} == {"same_mouse", "intra", "inter"}
    groups, _, _ = sample_groups(cfg, "opened")
    assert {len(x) for x in groups.values()} == {12}
    assert len(pca_figure(groups, cfg, cfg.analysis.pair).data[0].x) == 5
    assert len(pca_figure(groups, cfg, cfg.analysis.pair, summary=True).data) == 8
    assert len(heatmap(rows, "cosine", "opened", "lung", mouse).data[0].x) == 4
    assert len(boxplots(rows, "cosine").data) == 8
