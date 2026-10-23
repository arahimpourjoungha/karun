"""One matplotlib style for every figure the package and its validation suite draw.

The palette is a fixed categorical order (assigned by entity, never cycled),
checked for colour-vision-deficiency separation on a light surface; text and
axes are drawn in neutral inks so that colour only ever carries identity.
Figures are sized in inches for a two-column journal page (``WIDTH`` is the
full text width) and saved as vector PDF plus a 300 dpi PNG.

>>> from precisionwear.viz import style
>>> style.use()
>>> fig, axes = style.figure(1, 3)              # doctest: +SKIP
>>> style.label_panels(axes)                     # doctest: +SKIP
>>> style.save(fig, "e01_design", "paper/figures")   # doctest: +SKIP
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import matplotlib as mpl
import numpy as np

WIDTH = 7.2
"""Full text width in inches; a single column is about half of it."""

SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948")
"""Categorical colours in their fixed order (blue, orange, aqua, yellow, magenta, green, violet, red)."""

INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#8a8984"
GRID = "#e4e3df"
SURFACE = "#ffffff"
TRUTH = "#0b0b0b"
"""Planted ground truth is always drawn in ink (dashed for a line), never in a series colour."""

GOOD, BAD, REFUSED = "#1baf7a", "#e34948", "#d9d8d3"
"""Status fills for available / failed / refused cells."""

RC = {
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7.5, "axes.titlesize": 8, "axes.titleweight": "bold", "axes.labelsize": 7.5,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "legend.title_fontsize": 6.5,
    "text.color": INK, "axes.labelcolor": INK_SECONDARY, "axes.edgecolor": INK_MUTED,
    "xtick.color": INK_MUTED, "ytick.color": INK_MUTED, "xtick.labelcolor": INK_SECONDARY,
    "ytick.labelcolor": INK_SECONDARY, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.5, "axes.axisbelow": True, "axes.prop_cycle": mpl.cycler(color=list(SERIES)),
    "lines.linewidth": 1.4, "lines.markersize": 4, "errorbar.capsize": 0, "legend.frameon": False,
    "legend.handlelength": 1.6, "legend.borderaxespad": 0.3, "figure.dpi": 100, "savefig.dpi": 300,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "pdf.fonttype": 42, "ps.fonttype": 42,
    "svg.fonttype": "none", "axes.titlepad": 4, "axes.labelpad": 2,
}


def use() -> None:
    """Apply the style globally (idempotent); uses the non-interactive Agg backend."""
    mpl.use("Agg")
    mpl.rcParams.update(RC)


def figure(nrows: int = 1, ncols: int = 1, *, width: float = WIDTH, height: float | None = None,
           **kwargs):
    """A constrained-layout figure with ``nrows x ncols`` axes; height defaults to ~2.1 in per row."""
    import matplotlib.pyplot as plt
    use()
    h = 2.1 * nrows if height is None else height
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, h), layout="constrained", squeeze=False, **kwargs)
    return fig, axes.ravel() if axes.size > 1 else axes[0, 0]


def label_panels(axes: Iterable, *, start: str = "a") -> None:
    """Prefix each axes' title with a bold panel letter and left-align it.

    Titles are moved to the left edge so a letter can never collide with
    them; keep titles short enough to fit the panel width.
    """
    for k, ax in enumerate(axes):
        title = ax.get_title() or ax.get_title(loc="left")
        ax.set_title("")
        ax.set_title(f"{chr(ord(start) + k)}   {title}", loc="left", fontweight="bold")


def identity(ax, lo: float | None = None, hi: float | None = None, **kw) -> None:
    """The y = x line across the current (or given) range, in ink, dashed, behind the data."""
    if lo is None or hi is None:
        a, b = ax.get_xlim(), ax.get_ylim()
        lo, hi = min(a[0], b[0]), max(a[1], b[1])
    ax.plot([lo, hi], [lo, hi], color=TRUTH, ls="--", lw=0.8, zorder=0, **kw)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)


def nominal(ax, level: float, *, axis: str = "y", label: str | None = None) -> None:
    """A reference line at a nominal value (an error rate, a coverage)."""
    line = ax.axhline if axis == "y" else ax.axvline
    line(level, color=TRUTH, ls="--", lw=0.8, zorder=0.5, label=label)


def band(ax, x: Sequence[float], lo: Sequence[float], hi: Sequence[float], color: str, *, alpha: float = 0.18,
         **kw) -> None:
    """A shaded uncertainty band without an edge."""
    ax.fill_between(np.asarray(x, float), np.asarray(lo, float), np.asarray(hi, float), color=color,
                    alpha=alpha, lw=0, **kw)


def save(fig, name: str, folder: str | Path, *, formats: Sequence[str] = ("pdf", "png")) -> list[Path]:
    """Write ``<folder>/<name>.<fmt>`` for each format (PDF is vector) and close the figure."""
    import matplotlib.pyplot as plt
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for fmt in formats:
        p = folder / f"{name}.{fmt}"
        fig.savefig(p, format=fmt, metadata={"CreationDate": None} if fmt == "pdf" else None)
        paths.append(p)
    plt.close(fig)
    return paths


__all__ = ["BAD", "GOOD", "GRID", "INK", "INK_MUTED", "INK_SECONDARY", "RC", "REFUSED", "SERIES", "SURFACE",
           "TRUTH", "WIDTH", "band", "figure", "identity", "label_panels", "nominal", "save", "use"]
