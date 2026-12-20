"""PCA partagée et synthèses des distances dans l'espace initial."""
import numpy as np
import plotly.graph_objects as go
from plotly.colors import qualitative
from sklearn.decomposition import PCA

from src.statistics import Groups, sample_groups, DISTANCES
from src.study import MASKS, ORGANS, Study


def ellipsoid(points: np.ndarray, color: str) -> go.Surface:
    """Surface à un écart-type dans les directions propres."""
    values, axes = np.linalg.eigh(np.cov(points.T))
    u, v = np.mgrid[0:2*np.pi:25j, 0:np.pi:15j]
    sphere = np.stack([np.cos(u)*np.sin(v), np.sin(u)*np.sin(v), np.cos(v)], axis=-1)
    surface = points.mean(0) + (sphere * np.sqrt(values.clip(0))) @ axes.T
    return go.Surface(x=surface[..., 0], y=surface[..., 1], z=surface[..., 2],
                      opacity=.18, colorscale=[color, color], showscale=False, hoverinfo="skip")


def pca_figure(groups: Groups, cfg: Study, mice: tuple[str, ...],
               by_mouse: bool = False, summary: bool = False) -> go.Figure:
    a = cfg.analysis
    selected = {k: v for k, v in groups.items() if k[0] in mice}
    if set(mice) != {m for m, _ in selected} or not selected:
        raise ValueError("Souris absente ou sans organe admissible.")
    x = np.concatenate(list(selected.values()))
    if len(x) < 3:
        raise ValueError("Au moins trois points requis pour la PCA.")
    pca = PCA(3, svd_solver="randomized", random_state=a.seed)
    coords = pca.fit_transform(x)
    rng = np.random.default_rng(a.seed)
    fig = go.Figure()
    offset = 0
    for (mouse, organ), values in selected.items():
        points = coords[offset:offset + len(values)]
        offset += len(values)
        color = qualitative.Plotly[mice.index(mouse) if by_mouse else ORGANS.index(organ)]
        name = f"{mouse} · {organ}"
        if summary:
            fig.add_trace(ellipsoid(points, color))
            points = points.mean(0, keepdims=True)
        elif len(points) > a.display_limit:
            points = points[rng.choice(len(points), a.display_limit, replace=False)]
        fig.add_scatter3d(x=points[:, 0], y=points[:, 1], z=points[:, 2], mode="markers",
                          marker=dict(size=6 if summary else 2, color=color,
                                      symbol=("circle", "diamond")[mice.index(mouse)]), name=name)
    axes = {axis+"axis_title": f"PC{i+1} ({v:.1%})"
            for i, (axis, v) in enumerate(zip("xyz", pca.explained_variance_ratio_))}
    fig.update_layout(title=f"{a.view} · {a.mask} · variance cumulée {sum(pca.explained_variance_ratio_):.1%}",
                      scene=dict(**axes, aspectmode="data"), height=640)
    return fig


def heatmap(rows: list[dict], metric: str, mask: str, organ: str, mouse: str) -> go.Figure:
    within = organ == "same_mouse"
    pairs = {}
    for r in rows:
        if r["metric"] != metric or r["mask"] != mask:
            continue
        if within and r["mouse1"] == r["mouse2"] == mouse:
            pairs[r["organ1"], r["organ2"]] = r["ratio"]
        elif not within and r["organ1"] == r["organ2"] == organ:
            pairs[r["mouse1"], r["mouse2"]] = r["ratio"]
    keys = sorted({key for pair in pairs for key in pair})
    z = [[pairs.get((i, j), pairs.get((j, i), np.nan)) for i in keys] for j in keys]
    fig = go.Figure(go.Heatmap(x=keys, y=keys, z=z, colorscale="Viridis", zmin=0,
                              texttemplate="%{z:.2f}", hoverongaps=False))
    fig.update_layout(title=f"{metric} · {mask} · {mouse if within else organ}" if keys else "Aucune paire disponible")
    return fig


def boxplots(rows: list[dict], metric: str) -> go.Figure:
    fig = go.Figure()
    for mask in (*MASKS, "body"):
        for relation in ("intra", "inter"):
            subset = [r for r in rows if r["metric"] == metric and r["mask"] == mask and r["relation"] == relation]
            if subset:
                fig.add_box(x=[r["organ1"] for r in subset], y=[r["ratio"] for r in subset],
                            name=f"{mask} · {relation}", boxpoints="all")
    fig.update_layout(boxmode="group", title=metric, yaxis_title="Séparation / dispersion", height=550)
    return fig


def explore(cfg: Study, rows: list[dict]) -> None:
    import ipywidgets as w

    groups, scanners, _ = sample_groups(cfg, cfg.analysis.mask)
    mice = list(scanners)
    first, second = cfg.analysis.pair
    if first not in mice or second not in mice:
        first, second = mice[0], mice[-1]

    @w.interact(left=w.Dropdown(options=mice, value=first), right=w.Dropdown(options=mice, value=second),
                mode=["par organe", "par souris", "organes et souris", "barycentres"])
    def projection(left: str, right: str, mode: str) -> None:
        pair = (left,) if mode == "par organe" or left == right else (left, right)
        pca_figure(groups, cfg, pair, mode == "par souris", mode == "barycentres").show()

    @w.interact(metric=list(DISTANCES), mask=list(MASKS), mouse=mice,
                organ=["same_mouse", "body", "organs", *ORGANS[1:]])
    def ratios(metric: str, mask: str, mouse: str, organ: str) -> None:
        selected = {"body": "body", "organs": "opened"}.get(organ, mask)
        heatmap(rows, metric, selected, organ, mouse).show()
        boxplots(rows, metric).show()
