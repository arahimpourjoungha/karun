"""Power curves from a :func:`~precisionwear.planning.power_analysis` table."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..viz import style


def plot_power(table: pd.DataFrame, *, x: str = "n_subjects", hue: str | None = "n_sessions",
               y: str = "power", analysis: str | None = None, target: float | None = 0.8,
               analytic: bool = True, ax=None, colors: dict | None = None):
    """One line per ``hue`` level of ``y`` against ``x``, with 95 % Monte-Carlo bands.

    Cells the analysis refused (verdict 'refused') are left out of the line
    and marked with an open marker on the x axis, so a refusal is never drawn
    as zero power. Cells with any other non-'ok' verdict are drawn hollow.
    With ``analytic`` the closed-form approximation (``power_analytic``) is
    overlaid as a dashed line where available. ``y`` may be any rate column
    with an ``<y>_mcse`` partner (``power``, ``fpr``, ``coverage``) or
    ``bias``.

    Returns
    -------
    matplotlib Axes
    """
    if analysis is not None:
        table = table[table["analysis"] == analysis]
    if not len(table):
        raise ValueError("No rows to plot.")
    if ax is None:
        _, ax = style.figure(1, 1, width=style.WIDTH / 2, height=2.4)
    levels = sorted(table[hue].unique()) if hue else [None]
    colors = colors or {lv: style.SERIES[i % len(style.SERIES)] for i, lv in enumerate(levels)}
    for lv in levels:
        g = (table if lv is None else table[table[hue] == lv]).sort_values(x)
        c = colors[lv]
        refused = g["verdict"] == "refused"
        ok = g[~refused]
        label = None if lv is None else f"{hue} = {lv}"
        if len(ok):
            v = ok[y].to_numpy(float)
            se = ok[f"{y}_mcse"].to_numpy(float) if f"{y}_mcse" in ok else np.zeros_like(v)
            style.band(ax, ok[x], v - 1.96 * se, v + 1.96 * se, c)
            ax.plot(ok[x], v, color=c, label=label)
            bad = ok["verdict"] != "ok"
            ax.plot(ok.loc[~bad, x], v[~bad.to_numpy()], "o", color=c, ms=3)
            ax.plot(ok.loc[bad, x], v[bad.to_numpy()], "o", mfc="white", mec=c, ms=4)
            if analytic and y == "power" and ok["power_analytic"].notna().any():
                ax.plot(ok[x], ok["power_analytic"], color=c, ls="--", lw=0.9)
        if refused.any():
            ax.plot(g.loc[refused, x], np.zeros(int(refused.sum())), "x", color=c, ms=5,
                    label=None if len(ok) else f"{label} (refused)" if label else "refused")
    if target is not None and y == "power":
        style.nominal(ax, target)
    if y in ("power", "fpr", "coverage"):
        ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel(x.replace("_", " "))
    ax.set_ylabel(y.replace("_", " "))
    if hue:
        ax.legend()
    return ax
