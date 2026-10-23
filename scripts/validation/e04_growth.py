"""E4. Growth curves: recovery of the average slope and the slope variance, and where the gate refuses.

Design
------
Simulated studies (null preset otherwise) whose fNIRS activation grows by
``gamma_i`` map units per week, ``gamma_i ~ N(0.3, 0.15^2)``, 12 sessions per
person about 3 days apart. The outcome is the dlPFC region feature
(``fnirs:hbo_beta/task/dlPFC``) analysed with
:func:`~precisionwear.longitudinal.growth_curve` on the calendar axis
(``time='start'``, slope per day, reported per week), for 3-32 people.

* Default call (``random_slope=None``): from 8 people on the model has a
  random slope and reports its variance; below 8 it falls back to a random
  intercept. Reported: the fixed slope (mean and 95% interval over studies),
  the coverage of its 95% t interval (on the ``slope_df`` the model reports)
  for the planted 0.3, and the random-slope SD against the planted 0.15.
* Forced fit below the threshold (``random_slope=True, override=True``):
  what the slope SD would have been, to show why it is withheld.

The refusal map asks :func:`precisionwear.design.check` for ``growth_curve`` and
``growth_random_slope`` on every combination of 1-12 people and 1-8
sessions.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats

import _common as C
from _common import style

NAME = "e04_growth"
TITLE = "Growth curves and identification"
OUTPUTS = {
    "e04_growth.pdf/.png": "Figure E4: fixed slope recovery and CI coverage, random-slope SD recovery (default and "
                           "forced), refusal map people x sessions.",
    "e04_fits.csv": "Per replicate: n_subjects, fit (default/forced), fixed slope per week, its SE and df, random "
                    "slope flag, slope SD per week, planted values, CI coverage flag.",
    "e04_summary.csv": "Per n_subjects and fit: mean fixed slope with 95% interval, CI coverage with Wilson CI, "
                       "median and 5-95% range of the slope-SD estimate.",
    "e04_refusal.csv": "Gate outcome for each people x sessions combination: refused / intercept only / random slope.",
}

GAMMA, GAMMA_SD = 0.3, 0.15
FEATURE = "fnirs:hbo_beta/task/dlPFC"
PEOPLE = (3, 4, 6, 8, 12, 16, 24, 32)


def one(arg) -> list[dict]:
    from precisionwear.longitudinal import growth_curve
    from precisionwear.simulate import MapEffects
    n, seed = arg
    sim = C.brain_study(n, 12, seed, MapEffects(growth=GAMMA, growth_sd=GAMMA_SD, responsive=("dlPFC",)))
    rows = []
    fits = [("default", {})] + ([("forced", {"random_slope": True, "override": True})] if n < 8 else [])
    for name, kw in fits:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gc = growth_curve(sim.study, FEATURE, time="start", **kw)
        t = gc.table.iloc[0]
        rows.append(dict(n_subjects=n, seed=seed, fit=name, slope=7 * t["slope"], se=7 * t["slope_se"], df=t["slope_df"],
                         random_slope=bool(t["random_slope"]), slope_sd=7 * np.sqrt(max(t["slope_var"], 0.0))
                         if np.isfinite(t["slope_var"]) else np.nan, gamma=GAMMA, gamma_sd=GAMMA_SD))
    return rows


def refusal_map() -> pd.DataFrame:
    from helpers_longitudinal import feature_study
    from precisionwear.design import check
    rows = []
    for n in range(1, 13):
        for k in range(1, 9):
            st = feature_study({"ema:x": np.random.default_rng(n * 10 + k).normal(size=(n, k))})
            g, rs = check(st, "growth_curve"), check(st, "growth_random_slope")
            rows.append(dict(n_subjects=n, n_sessions=k, outcome="random slope" if rs else
                             "intercept only" if g else "refused", reason=g.reason if not g else rs.reason))
    return pd.DataFrame(rows)


def run(ctx: C.Context) -> dict:
    reps = ctx.n(150, 6)
    F = pd.DataFrame([r for rows in ctx.map(one, [(n, 8000 + 1000 * n + i) for n in PEOPLE for i in range(reps)],
                                            chunksize=4) for r in rows])
    half = stats.t.ppf(0.975, F["df"]) * F["se"]
    F["covered"] = (F["slope"] - half <= GAMMA) & (GAMMA <= F["slope"] + half)
    ctx.table(F, "e04_fits")
    rows = []
    for (n, fit), g in F.groupby(["n_subjects", "fit"]):
        m, cv = C.mean_ci(g["slope"]), C.rate(g["covered"])
        sd = g["slope_sd"].dropna()
        rows.append(dict(n_subjects=n, fit=fit, slope=m["mean"], slope_lo=g["slope"].quantile(0.025),
                         slope_hi=g["slope"].quantile(0.975), coverage=cv["rate"], coverage_lo=cv["lo"],
                         coverage_hi=cv["hi"], slope_sd_median=sd.median() if len(sd) else np.nan,
                         slope_sd_q05=sd.quantile(0.05) if len(sd) else np.nan,
                         slope_sd_q95=sd.quantile(0.95) if len(sd) else np.nan,
                         slope_sd_zero=float((sd < 1e-3).mean()) if len(sd) else np.nan, n_rep=len(g)))
    S = pd.DataFrame(rows)
    ctx.table(S, "e04_summary")
    M = refusal_map()
    ctx.table(M, "e04_refusal")
    plot(ctx, S, M)
    d = S[S.fit == "default"].set_index("n_subjects")
    f = S[S.fit == "forced"].set_index("n_subjects")
    return {"fixed_slope_mean_by_people": {int(n): C.r4(v) for n, v in d["slope"].items()},
            "fixed_slope_ci_coverage_by_people": {int(n): C.r4(v) for n, v in d["coverage"].items()},
            "slope_sd_median_by_people": {int(n): C.r4(v) for n, v in d["slope_sd_median"].items()},
            "forced_slope_sd_median_below_8": {int(n): C.r4(v) for n, v in f["slope_sd_median"].items()},
            "forced_slope_sd_5_95_below_8": {int(n): [C.r4(a), C.r4(b)] for n, a, b in
                                             zip(f.index, f["slope_sd_q05"], f["slope_sd_q95"])},
            "planted": {"gamma": GAMMA, "gamma_sd": GAMMA_SD}}


def plot(ctx, S, M) -> None:
    fig, axes = style.figure(1, 4, height=2.3)
    d = S[S.fit == "default"].sort_values("n_subjects")
    f = S[S.fit == "forced"].sort_values("n_subjects")
    for ax in axes[:3]:
        ax.axvspan(2.5, 7.5, color=style.REFUSED, alpha=0.45, lw=0, zorder=0)
        ax.set_xscale("log", base=2)
        ax.set_xticks(PEOPLE, [str(p) for p in PEOPLE])
        ax.minorticks_off()
        ax.set_xlabel("people")
    ax = axes[0]
    ax.plot(d["n_subjects"], d["slope"], color=style.SERIES[0], marker="o", ms=3, label="estimate (2.5-97.5%)")
    style.band(ax, d["n_subjects"], d["slope_lo"], d["slope_hi"], style.SERIES[0])
    style.nominal(ax, GAMMA, label="planted")
    ax.set_ylabel("average slope (units / week)")
    ax.set_title("Fixed slope")
    ax.legend(loc="upper right", fontsize=5.5)
    ax.text(3.1, ax.get_ylim()[0], "slope variance\nwithheld", fontsize=5.5, color=style.INK_SECONDARY, va="bottom")

    ax = axes[1]
    ax.errorbar(d["n_subjects"], d["coverage"], yerr=C.yerr(d["coverage"], d["coverage_lo"], d["coverage_hi"]),
                color=style.SERIES[0], marker="o", ms=3, label="default fit")
    if len(f):
        ax.errorbar(f["n_subjects"] * 1.05, f["coverage"], yerr=C.yerr(f["coverage"], f["coverage_lo"], f["coverage_hi"]), color=style.SERIES[1], marker="s", ms=3, lw=0,
                    elinewidth=1, label="forced random slope")
    style.nominal(ax, 0.95, label="nominal 95%")
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("coverage of 95% CI")
    ax.set_title("Fixed-slope CI coverage")
    ax.legend(loc="lower right", fontsize=5.5)

    ax = axes[2]
    q = d.dropna(subset=["slope_sd_median"])
    ax.plot(q["n_subjects"], q["slope_sd_median"], color=style.SERIES[0], marker="o", ms=3, label="default (median, 5-95%)")
    style.band(ax, q["n_subjects"], q["slope_sd_q05"], q["slope_sd_q95"], style.SERIES[0])
    if len(f):
        ax.errorbar(f["n_subjects"], f["slope_sd_median"], yerr=C.yerr(f["slope_sd_median"], f["slope_sd_q05"], f["slope_sd_q95"]), color=style.SERIES[1], marker="s", ms=3, lw=0,
                    elinewidth=1, label="forced (override)")
    style.nominal(ax, GAMMA_SD, label="planted")
    ax.set_ylabel("slope SD (units / week)")
    ax.set_title("Random-slope SD")
    ax.legend(loc="upper right", fontsize=5.5)

    ax = axes[3]
    from matplotlib.colors import ListedColormap
    code = {"refused": 0, "intercept only": 1, "random slope": 2}
    G = M.pivot(index="n_sessions", columns="n_subjects", values="outcome").replace(code).to_numpy(float)
    ax.imshow(G, origin="lower", cmap=ListedColormap([style.REFUSED, "#f2c86b", style.GOOD]), vmin=-0.5, vmax=2.5,
              aspect="auto", extent=(0.5, 12.5, 0.5, 8.5), interpolation="nearest")
    ax.grid(False)
    ax.set_xticks(range(1, 13, 2))
    ax.set_xlabel("people")
    ax.set_ylabel("sessions per person")
    ax.set_title("What the gate allows")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=style.GOOD, label="random slope"), Patch(color="#f2c86b", label="intercept only"),
                       Patch(color=style.REFUSED, label="refused")], loc="upper left", fontsize=5.5,
              facecolor="white", frameon=True, framealpha=0.9, edgecolor="none")
    style.label_panels(axes)
    ctx.figure(fig, NAME)


if __name__ == "__main__":
    C.main(__import__(__name__))
