"""Channel values and channel-to-channel connectivity drawn on the cortex.

fNIRS measures a few centimetres under each source-detector pair, so a
channel's value is drawn as a patch on the cortical surface under the
channel's MNI midpoint: each channel is moved to the nearest vertex of the
fsaverage pial surface, and every vertex within ``radius`` mm takes a
Gaussian-weighted (``sigma`` mm) average of the channels around it. That is a
display convention, not a reconstruction; report the channel statistics as
the result and use the render to show where they are.

Needs the optional ``nilearn`` dependency (``pip install karun[brain]``). The
default ``fsaverage5`` mesh ships with nilearn; ``mesh="fsaverage"`` (finer,
for print) is downloaded once on first use.

>>> from karun.viz import brain
>>> fig = brain.surface_map(t_values)                          # doctest: +SKIP
>>> fig = brain.connectivity_map(matrix, top=0.05)             # doctest: +SKIP
>>> fig = brain.connectivity_matrix(matrix)                    # doctest: +SKIP
"""
from __future__ import annotations

from functools import lru_cache
from importlib import resources
from typing import Sequence

import numpy as np
import pandas as pd

from . import style

VIEWS = {"left": (0, 180), "front": (0, 90), "right": (0, 0), "top": (90, 270), "back": (0, 270)}
"""Camera (elevation, azimuth) for each named view of the whole brain."""


def _nilearn():
    from importlib.util import find_spec
    if find_spec("nilearn") is None:    # pragma: no cover - exercised only without the extra
        raise ImportError("karun.viz.brain needs nilearn: pip install 'karun[brain]'")
    from nilearn import datasets, plotting
    return datasets, plotting


def channel_positions(table: pd.DataFrame | None = None) -> pd.DataFrame:
    """MNI midpoints of the wNIRS headband's long channels, in the order of the simulator's maps.

    Columns: label (``S1-D10``), region (``L_dlPFC``), hemisphere, x, y, z.
    With ``table`` (columns label or S and D, plus x, y, z or MidX, MidY,
    MidZ), positions for another montage are taken from it instead.
    """
    if table is not None:
        t = table.rename(columns={"MidX": "x", "MidY": "y", "MidZ": "z"}).copy()
        if "label" not in t and {"S", "D"} <= set(t):
            t["label"] = "S" + t["S"].astype(str) + "-D" + t["D"].astype(str)
        missing = {"label", "x", "y", "z"} - set(t)
        if missing:
            raise ValueError(f"channel table is missing {sorted(missing)}")
        return t.reset_index(drop=True)
    from karun.simulate.maps import fnirs_channels
    ch = fnirs_channels()
    with resources.as_file(resources.files("karun") / "data" / "channel_mni_pfc.csv") as f:
        mni = pd.read_csv(f)
    m = ch.merge(mni.rename(columns={"SourceID": "S", "DetectorID": "D", "MidX": "x", "MidY": "y", "MidZ": "z"})
                 [["S", "D", "x", "y", "z"]], on=["S", "D"], how="left")
    return m[["label", "region", "hemisphere", "x", "y", "z"]]


@lru_cache(maxsize=4)
def cortex(mesh: str = "fsaverage5") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Both hemispheres of the fsaverage pial surface as one mesh: vertices (n x 3), faces, sulcal depth."""
    datasets, _ = _nilearn()
    surf = datasets.load_fsaverage(mesh)["pial"]
    sulc = datasets.load_fsaverage_data(mesh=mesh, mesh_type="pial", data_type="sulcal")
    L, R = surf.parts["left"], surf.parts["right"]
    xyz = np.vstack([L.coordinates, R.coordinates]).astype(float)
    faces = np.vstack([L.faces, R.faces + len(L.coordinates)])
    depth = np.concatenate([np.asarray(sulc.data.parts["left"]), np.asarray(sulc.data.parts["right"])])
    return xyz, faces, depth


def _xyz(positions) -> np.ndarray:
    if positions is None:
        positions = channel_positions()
    if isinstance(positions, pd.DataFrame):
        positions = positions[["x", "y", "z"]].to_numpy(float)
    xyz = np.asarray(positions, float)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("positions must be n x 3 (x, y, z in MNI mm)")
    return xyz


def project(positions=None, mesh: str = "fsaverage5") -> np.ndarray:
    """Each channel's position moved to the nearest cortical vertex (NaN rows stay NaN)."""
    xyz = _xyz(positions)
    verts = cortex(mesh)[0]
    out = np.full_like(xyz, np.nan)
    ok = np.isfinite(xyz).all(1)
    if ok.any():
        d = ((verts[:, None, :] - xyz[None, ok]) ** 2).sum(-1)
        out[ok] = verts[np.argmin(d, axis=0)]
    return out


def vertex_values(values: Sequence[float], positions=None, *, mesh: str = "fsaverage5", sigma: float = 7.0,
                  radius: float = 15.0) -> np.ndarray:
    """Channel values spread onto the cortex; vertices no channel reaches are NaN."""
    v = np.asarray(values, float)
    anchors = project(positions, mesh)
    if len(v) != len(anchors):
        raise ValueError(f"{len(v)} values for {len(anchors)} channel positions")
    ok = np.isfinite(v) & np.isfinite(anchors).all(1)
    verts = cortex(mesh)[0]
    out = np.full(len(verts), np.nan)
    if not ok.any():
        return out
    d = np.sqrt(((verts[:, None, :] - anchors[None, ok]) ** 2).sum(-1))
    w = np.exp(-0.5 * (d / sigma) ** 2) * (d <= radius)
    den = w.sum(1)
    hit = den > 1e-3
    out[hit] = (w[hit] * v[ok]).sum(1) / den[hit]
    return out


def surface_map(values: Sequence[float], positions=None, *, views: Sequence[str] = ("left", "front", "right"),
                mesh: str = "fsaverage5", sigma: float = 7.0, radius: float = 15.0, vmax: float | None = None,
                threshold: float | None = None, cmap: str = "RdBu_r", label: str = "", title: str | None = None,
                width: float = style.WIDTH, fig=None):
    """Channel values on the cortex, one panel per view, under a shared symmetric colour bar.

    Parameters
    ----------
    values
        One value per channel (a t-map, a mean beta, an ICC), in the order of ``positions``.
    positions
        Channel MNI positions (n x 3 array or a table from :func:`channel_positions`);
        default the wNIRS headband.
    threshold
        Absolute values below it are left as bare cortex.
    fig
        Draw into this figure (or subfigure) instead of a new one.
    """
    _, plotting = _nilearn()
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    style.use()
    verts, faces, depth = cortex(mesh)
    vv = vertex_values(values, positions, mesh=mesh, sigma=sigma, radius=radius)
    finite = np.asarray(values, float)
    if vmax is None:
        vmax = float(np.nanmax(np.abs(finite))) if np.isfinite(finite).any() else 1.0
    shown = np.where(np.isfinite(vv), vv, 0.0)
    if threshold is not None:
        shown = np.where(np.abs(shown) >= threshold, shown, 0.0)
    if fig is None:
        fig = plt.figure(figsize=(width, width / (len(views) + 0.35) * 0.95))
    n = len(views)
    gs = fig.add_gridspec(1, n + 1, width_ratios=[1] * n + [0.06], wspace=0.0)
    for k, view in enumerate(views):
        ax = fig.add_subplot(gs[0, k], projection="3d")
        plotting.plot_surf_stat_map((verts, faces), shown, bg_map=depth, view=VIEWS.get(view, view), cmap=cmap,
                                    vmin=-vmax, vmax=vmax, threshold=threshold if threshold else 1e-9,
                                    colorbar=False, bg_on_data=True, axes=ax, figure=fig)
        ax.set_title(view if isinstance(view, str) else "", fontsize=7.5, color=style.INK_SECONDARY, pad=-4)
        ax.set_box_aspect(None, zoom=1.35)
        _rasterize(ax)
    cax = fig.add_subplot(gs[0, n])
    pos = cax.get_position()
    cax.set_position([pos.x0, pos.y0 + pos.height * 0.2, pos.width, pos.height * 0.6])
    cb = fig.colorbar(ScalarMappable(Normalize(-vmax, vmax), cmap), cax=cax)
    cb.outline.set_visible(False)
    cb.set_label(label, fontsize=7)
    cb.ax.tick_params(labelsize=6.5, length=2)
    if title:
        fig.suptitle(title, fontsize=8, fontweight="bold")
    return fig


def _rasterize(ax) -> None:
    """Draw the mesh as an image in vector output: a cortex has hundreds of thousands of faces."""
    for c in ax.collections:
        c.set_rasterized(True)


def _glass(ax, verts, faces, depth, view) -> None:
    """A translucent cortex: faces shaded by sulcal depth, drawn first so edges and nodes stay on top."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    shade = depth[faces].mean(1)
    lo, hi = np.percentile(shade, [2, 98])
    g = 0.85 - 0.35 * np.clip((shade - lo) / (hi - lo), 0, 1)
    pc = Poly3DCollection(verts[faces], facecolors=np.c_[g, g, g, np.full(len(g), 0.10)], edgecolors="none",
                          zorder=0)
    ax.add_collection3d(pc)
    ax.computed_zorder = False
    lim = np.c_[verts.min(0), verts.max(0)]
    ax.set_xlim(*lim[0]); ax.set_ylim(*lim[1]); ax.set_zlim(*lim[2])
    ax.set_box_aspect(lim[:, 1] - lim[:, 0])
    ax.view_init(*view)
    ax.set_axis_off()


def _top_edges(matrix: np.ndarray, top: float | int | None, threshold: float | None):
    M = np.asarray(matrix, float)
    i, j = np.triu_indices(len(M), 1)
    w = M[i, j]
    ok = np.isfinite(w)
    i, j, w = i[ok], j[ok], w[ok]
    if threshold is not None:
        keep = np.abs(w) >= threshold
    else:
        k = int(round(top * len(w))) if isinstance(top, float) and top < 1 else int(top or len(w))
        keep = np.zeros(len(w), bool)
        keep[np.argsort(-np.abs(w))[:max(k, 1)]] = True
    return i[keep], j[keep], w[keep]


def connectivity_map(matrix, positions=None, *, top: float | int = 0.05, threshold: float | None = None,
                     views: Sequence[str] = ("front", "top"), mesh: str = "fsaverage5", cmap: str = "RdBu_r",
                     vmax: float | None = None, node_colors=None, label: str = "", width: float = style.WIDTH,
                     fig=None):
    """The strongest channel-to-channel connections drawn over a translucent cortex.

    Nodes sit on the cortex under each channel (see :func:`project`). Edges are
    the ``top`` fraction (a float below 1) or number (an int) of pairs by
    absolute weight, or every pair with ``|weight| >= threshold``; colour is
    the weight and width its rank.
    """
    _nilearn()
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    style.use()
    M = np.asarray(matrix, float)
    nodes = project(positions, mesh)
    if M.shape != (len(nodes), len(nodes)):
        raise ValueError(f"matrix is {M.shape} for {len(nodes)} channel positions")
    i, j, w = _top_edges(M, top, threshold)
    if vmax is None:
        vmax = float(np.nanmax(np.abs(w))) if len(w) else 1.0
    norm = Normalize(-vmax, vmax)
    cm = plt.get_cmap(cmap)
    verts, faces, depth = cortex(mesh)
    node_colors_default = node_colors is None
    if node_colors is None:
        pos = positions if isinstance(positions, pd.DataFrame) else (channel_positions() if positions is None else None)
        hemi = pos["hemisphere"].tolist() if pos is not None and "hemisphere" in pos else ["L"] * len(nodes)
        node_colors = [style.SERIES[0] if h == "L" else style.SERIES[1] if h == "R" else style.INK_MUTED
                       for h in hemi]
    if fig is None:
        fig = plt.figure(figsize=(width, width / (len(views) + 0.3) * 0.95))
    n = len(views)
    gs = fig.add_gridspec(1, n + 1, width_ratios=[1] * n + [0.06], wspace=0.0)
    order = np.argsort(np.abs(w))
    lw = 0.6 + 2.2 * (np.argsort(order) + 1) / max(len(w), 1)
    for k, view in enumerate(views):
        ax = fig.add_subplot(gs[0, k], projection="3d")
        _glass(ax, verts, faces, depth, VIEWS.get(view, view))
        ok = np.isfinite(nodes).all(1)
        for a, b, wt, lwk in zip(i[order], j[order], w[order], lw[order]):
            if ok[a] and ok[b]:
                ax.plot(*np.c_[nodes[a], nodes[b]], color=cm(norm(wt)), lw=lwk, solid_capstyle="round", zorder=5)
        ax.scatter(*nodes[ok].T, s=14, c=np.asarray(node_colors, dtype=object)[ok].tolist(), edgecolors="white",
                   linewidths=0.4, depthshade=False, zorder=6)
        ax.set_title(view if isinstance(view, str) else "", fontsize=7.5, color=style.INK_SECONDARY, pad=-4)
        ax.set_box_aspect(ax.get_box_aspect(), zoom=1.35)
        _rasterize(ax)
    if node_colors_default:
        from matplotlib.lines import Line2D
        fig.legend(handles=[Line2D([], [], marker="o", lw=0, ms=4, color=style.SERIES[0], label="left hemisphere"),
                            Line2D([], [], marker="o", lw=0, ms=4, color=style.SERIES[1], label="right hemisphere")],
                   loc="lower center", ncol=2, fontsize=6.5, frameon=False, bbox_to_anchor=(0.45, 0.0))
    cax = fig.add_subplot(gs[0, n])
    p = cax.get_position()
    cax.set_position([p.x0, p.y0 + p.height * 0.2, p.width, p.height * 0.6])
    cb = fig.colorbar(ScalarMappable(norm, cm), cax=cax)
    cb.outline.set_visible(False)
    cb.set_label(label, fontsize=7)
    cb.ax.tick_params(labelsize=6.5, length=2)
    return fig


def connectivity_matrix(matrix, labels: Sequence[str] | None = None, regions: Sequence[str] | None = None, *,
                        cmap: str = "RdBu_r", vmax: float | None = None, label: str = "", ax=None):
    """The channel-by-channel matrix, ordered by region, with region boundaries and names.

    ``regions`` defaults to the headband's regions when the matrix has one
    row per channel of :func:`channel_positions`.
    """
    import matplotlib.pyplot as plt
    style.use()
    M = np.asarray(matrix, float).copy()
    n = len(M)
    if regions is None:
        pos = channel_positions()
        regions = pos["region"].tolist() if len(pos) == n else [""] * n
        labels = pos["label"].tolist() if labels is None and len(pos) == n else labels
    regions = list(regions)
    key = [(r.split("_", 1)[-1], r) for r in regions]
    order = sorted(range(n), key=lambda k: (key[k], k))
    M = M[np.ix_(order, order)]
    np.fill_diagonal(M, np.nan)
    if vmax is None:
        vmax = float(np.nanmax(np.abs(M))) if np.isfinite(M).any() else 1.0
    if ax is None:
        _, ax = plt.subplots(figsize=(3.4, 3.1), layout="constrained")
    im = ax.imshow(M, cmap=cmap, vmin=-vmax, vmax=vmax, interpolation="nearest")
    rs = [regions[k] for k in order]
    edges = [k for k in range(1, n) if rs[k] != rs[k - 1]]
    for e in edges:
        ax.axhline(e - 0.5, color="white", lw=1.2)
        ax.axvline(e - 0.5, color="white", lw=1.2)
    starts = [0, *edges]
    ends = [*edges, n]
    keep = [b - a >= 2 for a, b in zip(starts, ends)]       # one-channel regions are left unlabelled
    mids = [(a + b - 1) / 2 for a, b, k in zip(starts, ends, keep) if k]
    names = [rs[a].replace("_", " ") for a, k in zip(starts, keep) if k]
    ax.set_xticks(mids, names, rotation=90, fontsize=6)
    ax.set_yticks(mids, names, fontsize=6)
    ax.tick_params(length=0)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = ax.figure.colorbar(im, ax=ax, shrink=0.7, pad=0.02)
    cb.outline.set_visible(False)
    cb.set_label(label, fontsize=7)
    cb.ax.tick_params(labelsize=6.5, length=2)
    return ax
