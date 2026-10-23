"""The GUI's figures, drawn in the package style (:mod:`precisionwear.viz.style`).

Each function takes a result the package returned and gives a matplotlib
figure; :func:`to_png` turns it into the bytes the app shows and the report
embeds. Colour carries identity only (a subject, a model, a reason), in the
style's fixed categorical order.
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd

from ..viz import style

DPI = 150


def to_png(fig) -> bytes:
    """PNG bytes of ``fig``, which is closed."""
    import matplotlib.pyplot as plt
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI)
    plt.close(fig)
    return buf.getvalue()


def _colour(i: int) -> str:
    return style.SERIES[i % len(style.SERIES)]


def _empty(ax, text: str) -> None:
    ax.text(0.5, 0.5, text, ha="center", va="center", transform=ax.transAxes, color=style.INK_SECONDARY,
            wrap=True)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)


# ---- alignment ------------------------------------------------------------------------------------------------

def coverage_figure(coverage: pd.DataFrame):
    """Share of sessions per feature that got a value, and why the rest did not."""
    counts = pd.crosstab(coverage["modality"] + ":" + coverage["feature"], coverage["reason"])
    share = counts.div(counts.sum(axis=1), axis=0)
    reasons = ["ok"] + sorted(c for c in share.columns if c != "ok")
    share = share.reindex(columns=reasons, fill_value=0.0).sort_index(ascending=False)
    fig, ax = style.figure(1, 1, width=style.WIDTH, height=0.9 + 0.22 * len(share))
    left = np.zeros(len(share))
    for i, r in enumerate(reasons):
        colour = style.GOOD if r == "ok" else _colour(i)
        ax.barh(share.index, share[r], left=left, color=colour, label=r, height=0.7)
        left += share[r].to_numpy()
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of sessions")
    ax.set_title("Alignment coverage by feature", loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), title="reason")
    ax.grid(axis="y", visible=False)
    return fig


# ---- reliability ---------------------------------------------------------------------------------------------

def reliability_figure(table: pd.DataFrame):
    """Split-half similarity against sessions averaged, per subject, with the between-person null."""
    fig, ax = style.figure(1, 1, width=style.WIDTH * 0.6, height=2.6)
    for i, (s, g) in enumerate(table.groupby("subject")):
        ax.plot(g["k"], g["r"], color=_colour(i), lw=1.0, alpha=0.85, label=str(s))
    mean = table.groupby("k")["r"].mean()
    ax.plot(mean.index, mean.to_numpy(), color=style.INK, lw=2.0, label="mean")
    if "null_r" in table and table["null_r"].notna().any():
        null = table.groupby("k")["null_r"].mean()
        ax.plot(null.index, null.to_numpy(), color=style.INK, ls="--", lw=1.0, label="other people (null)")
    ax.set_xlabel("sessions averaged (k)")
    ax.set_ylabel("similarity to reference map (r)")
    ax.set_title("Reliability curve", loc="left")
    ax.legend(ncol=2, loc="lower right")
    return fig


def fingerprint_figure(fp):
    """Session-by-session similarity, and within- versus between-person similarity."""
    fig, (a, b) = style.figure(1, 2, height=2.8)
    sim = np.asarray(fp.similarity, float)
    if sim.ndim == 2 and sim.size:
        im = a.imshow(sim, cmap="viridis", interpolation="nearest")
        fig.colorbar(im, ax=a, shrink=0.8, label="r")
        a.grid(False)
        a.set_xlabel("session")
        a.set_ylabel("session")
    else:
        _empty(a, "no similarity matrix")
    a.set_title("Session similarity", loc="left")
    within, between = np.asarray(fp.within, float), np.asarray(fp.between, float)
    bins = np.linspace(np.nanmin(np.r_[within, between, 0]), np.nanmax(np.r_[within, between, 1]), 30)
    b.hist(between[np.isfinite(between)], bins=bins, color=style.SERIES[1], alpha=0.7, label="between people")
    b.hist(within[np.isfinite(within)], bins=bins, color=style.SERIES[0], alpha=0.7, label="within a person")
    b.set_xlabel("similarity (r)")
    b.set_ylabel("pairs")
    b.set_title(f"Identification {fp.id_accuracy:.0%} (chance {fp.chance:.0%})", loc="left")
    b.legend()
    return fig


def gtheory_figure(g):
    """Variance components, and R_c and R_1F against the number of elements averaged."""
    fig, (a, b) = style.figure(1, 2, height=2.6)
    comp = g.components
    a.barh(comp["component"][::-1], comp["pct"][::-1], color=style.SERIES[0])
    a.set_xlabel("% of variance")
    a.set_title("Variance components", loc="left")
    a.grid(axis="y", visible=False)
    proj = g.projection
    b.plot(proj["k"], proj["Rc"], color=style.SERIES[0], marker="o", label="R_c (within-person change)")
    b.plot(proj["k"], proj["R1F"], color=style.SERIES[1], marker="o", label="R_1F (between-person differences)")
    b.set_ylim(0, 1)
    b.set_xlabel("elements averaged (k)")
    b.set_ylabel("reliability")
    b.set_title("Two reliabilities", loc="left")
    b.legend(loc="lower right")
    return fig


# ---- change -----------------------------------------------------------------------------------------------------

MODEL_COLOURS = {"constant": style.INK_MUTED, "trend": style.SERIES[0], "step": style.SERIES[1]}


def change_figure(series: pd.DataFrame, table: pd.DataFrame, value: str):
    """Each subject's series coloured by the detected model, and how often each model was chosen."""
    fig, (a, b) = style.figure(1, 2, height=2.6)
    model = table.drop_duplicates("subject").set_index("subject")["model"]
    for s, g in series.groupby("subject"):
        m = model.get(s, "constant")
        a.plot(g["order"], g[value], color=MODEL_COLOURS.get(m, style.INK_MUTED), lw=1.0, marker="o", ms=2)
    for m, c in MODEL_COLOURS.items():
        a.plot([], [], color=c, label=m)
    a.legend(title="detected")
    a.set_xlabel("session order")
    a.set_ylabel(value)
    a.set_title("Series by detected model", loc="left")
    counts = table["model"].value_counts().reindex(list(MODEL_COLOURS), fill_value=0)
    b.bar(counts.index, counts.to_numpy(), color=[MODEL_COLOURS[m] for m in counts.index])
    b.set_ylabel("subjects x elements")
    b.set_title("Models chosen", loc="left")
    b.grid(axis="x", visible=False)
    return fig


def growth_figure(gc):
    """Per-subject descriptive slopes beside the population slope and its 95% interval."""
    fig, ax = style.figure(1, 1, width=style.WIDTH * 0.6, height=0.9 + 0.2 * max(len(gc.per_subject), 4))
    ps = gc.per_subject.sort_values("slope")
    ax.scatter(ps["slope"], ps["subject"].astype(str), color=style.SERIES[0], s=14, zorder=3, label="subject slope")
    row = gc.table.iloc[0]
    lo, hi = row["slope"] - 1.96 * row["slope_se"], row["slope"] + 1.96 * row["slope_se"]
    ax.axvspan(lo, hi, color=style.SERIES[1], alpha=0.18, lw=0)
    ax.axvline(row["slope"], color=style.SERIES[1], lw=1.4, label="population slope (95% CI)")
    ax.axvline(0, color=style.INK, ls="--", lw=0.8)
    ax.set_xlabel("slope per time unit")
    ax.set_title("Growth: individual and population slopes", loc="left")
    ax.legend(loc="lower right")
    return fig


# ---- coupling -------------------------------------------------------------------------------------------------

def coupling_figure(data: pd.DataFrame, x: str, y: str, row: pd.Series):
    """Within-person (person-mean-centred) and between-person (person means) views of one pair."""
    fig, (a, b) = style.figure(1, 2, height=2.6)
    d = data[["subject", x, y]].dropna()
    cx = d[x] - d.groupby("subject")[x].transform("mean")
    cy = d[y] - d.groupby("subject")[y].transform("mean")
    for i, s in enumerate(d["subject"].unique()):
        m = (d["subject"] == s).to_numpy()
        a.scatter(cx[m], cy[m], s=8, color=_colour(i), alpha=0.8)
    if np.isfinite(row.get("beta_within", np.nan)):
        xs = np.linspace(cx.min(), cx.max(), 2)
        a.plot(xs, row["beta_within"] * xs, color=style.INK, lw=1.4)
    a.set_xlabel(f"{x} (deviation from own mean)")
    a.set_ylabel(f"{y} (deviation)")
    a.set_title(f"Within-person: b = {row.get('beta_within', np.nan):+.3g}", loc="left")
    means = d.groupby("subject")[[x, y]].mean()
    b.scatter(means[x], means[y], color=style.SERIES[0], s=16)
    bb = row.get("beta_between", np.nan)
    if np.isfinite(bb):
        b.set_title(f"Between-person: b = {bb:+.3g}", loc="left")
    else:
        b.set_title("Between-person: withheld", loc="left")
    b.set_xlabel(f"{x} (person mean)")
    b.set_ylabel(f"{y} (person mean)")
    return fig


def lagged_figure(table: pd.DataFrame, x: str, y: str):
    """Within-person correlation of x at t with y at t + k, for each k."""
    fig, ax = style.figure(1, 1, width=style.WIDTH * 0.6, height=2.4)
    sig = table["q"] < 0.05
    ax.bar(table["lag"], table["r"], color=np.where(sig, style.SERIES[0], style.REFUSED))
    ax.axhline(0, color=style.INK, lw=0.6)
    ax.set_xlabel(f"lag k ({x} at t, {y} at t + k)")
    ax.set_ylabel("within-person r")
    ax.set_title("Lagged coupling (filled: q < 0.05)", loc="left")
    ax.grid(axis="x", visible=False)
    return fig


# ---- intervention ---------------------------------------------------------------------------------------------

def intervention_figure(effects: pd.DataFrame | None, diagnostic):
    """Per-person Hedges' g with bootstrap CI for each feature, and how strongly phase tracks time per person."""
    rows = [] if effects is None or not len(effects) else \
        list(effects[["measure", "task"]].drop_duplicates().itertuples(index=False, name=None))
    fig, (a, b) = style.figure(1, 2, height=1.0 + 0.45 * max(len(rows), 3))
    if rows:
        subjects = sorted(effects["subject"].astype(str).unique())
        offset = {s: (k - (len(subjects) - 1) / 2) * 0.6 / max(len(subjects), 1) for k, s in enumerate(subjects)}
        for k, s in enumerate(subjects):
            e = effects[effects["subject"].astype(str) == s]
            y = [rows.index((m, t)) + offset[s] for m, t in zip(e["measure"], e["task"])]
            a.errorbar(e["g"], y, xerr=[e["g"] - e["g_low"], e["g_high"] - e["g"]], fmt="o", ms=2.5,
                       color=_colour(k), elinewidth=0.6, label=s)
        a.set_yticks(range(len(rows)), [m.split("/")[-1] + ("" if t == "all" else f" ({t})") for m, t in rows])
        a.axvline(0, color=style.INK, ls="--", lw=0.8)
        a.invert_yaxis()
        a.set_xlabel("Hedges' g (treatment - baseline)")
        a.legend(title="subject", loc="upper left", bbox_to_anchor=(1.0, 1.0))
        a.grid(axis="y", visible=False)
    else:
        _empty(a, "no phase effects")
    a.set_title("Per-person phase effects (95% CI)", loc="left")
    ps = diagnostic.per_subject
    b.barh(ps["subject"].astype(str), ps["r_phase_time"], color=style.SERIES[1])
    b.set_xlim(0, 1)
    b.invert_yaxis()
    b.set_xlabel("r(phase, time)")
    b.set_title("Phase-time confound per person", loc="left")
    b.grid(axis="y", visible=False)
    return fig


# ---- dynamics -------------------------------------------------------------------------------------------------

def var_figure(mean_coefs: np.ndarray, variables: list[str], n: int):
    """The lag-1 coefficient matrix averaged over people (row: predicted, column: predictor)."""
    k = len(variables)
    fig, ax = style.figure(1, 1, width=min(style.WIDTH, 2.2 + 0.9 * k), height=1.6 + 0.6 * k)
    lim = max(float(np.nanmax(np.abs(mean_coefs))), 1e-9)
    im = ax.imshow(mean_coefs, cmap="RdBu_r", vmin=-lim, vmax=lim)
    for i in range(k):
        for j in range(k):
            v = mean_coefs[i, j]
            ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=6.5,
                    color=style.SURFACE if abs(v) > 0.6 * lim else style.INK)
    short = [v.split(":", 1)[-1] for v in variables]
    ax.set_xticks(range(k), [f"{s} (t-1)" for s in short], rotation=30, ha="right")
    ax.set_yticks(range(k), [f"{s} (t)" for s in short])
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="coefficient")
    ax.set_title(f"Mean VAR(1) coefficients, {n} people", loc="left")
    return fig


__all__ = ["change_figure", "coupling_figure", "coverage_figure", "fingerprint_figure", "growth_figure",
           "gtheory_figure", "intervention_figure", "lagged_figure", "reliability_figure", "to_png", "var_figure"]
