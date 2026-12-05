"""E16. Simulation-based power and design planning: what a design can detect, and what it cannot identify.

Design
------
Every number comes from :func:`precisionwear.planning.power_analysis`, which
simulates studies with :mod:`precisionwear.simulate` (fNIRS activation maps,
one task; effects in within-person SD units of the dlPFC region mean, the
session-to-session SD with no planted effect), runs the package's estimators
on them and scores each design cell by power, the false-positive rate (FPR)
of the same design with the tested effect removed (same seeds), bias, 95 %
interval coverage and design-gate refusals, each with its Monte-Carlo SE.

(a) Staggered intervention. Treatment step 0.4 SD, linear drift 0.05 SD per
week; switch sessions spread over the middle 30-70 % of the series;
:func:`~precisionwear.intervention.multilevel_phase_effect` with a free time
course (``phase_period``). Grid: 6-48 people x 10-40 sessions. Power and FPR
against the stepped-wedge design-effect approximation
(:func:`~precisionwear.planning.phase_power`).

(b) Blocked versus staggered under drift. Practice-like saturating drift
``1.5 (1 - exp(-weeks / 1))`` SD; treatment 0.5 SD (bias, coverage, power)
or 0 (FPR); 20 sessions; 10, 30 and 90 people; every person switching at
session 11 (blocked) or switches spread over sessions 7-15 (staggered).
Estimators: the period and linear-time multilevel models, per-person
linear-time adjustment combined across people (``order_adjusted``) and the
unadjusted pre/post difference (``prepost``).

(c) Coupling. No intervention; region-mood coupling 0.25 SD per SD of mood
(within-person r = 0.24), predictor = session-day mean of 5 EMA prompts
(loading 0.8, compliance 0.8);
:func:`~precisionwear.coupling.coupling` within effect against 5-40 people x
10-40 sessions. The planted value is the slope on the observed EMA mean
(latent coupling x EMA attenuation).

(d) Agreement with closed forms: simulated power against the approximations
for (a) and (c); G-theory R_c (all 31 channels) and its single-channel value
against Spearman-Brown from the planted variance components, for two error
variances.

(e) Worked grant example. "Which design detects a 0.5-SD within-person
treatment effect with 80 % power?" Effect heterogeneous between people (SD
0.5), person-specific linear drift (0.05 +- 0.03 SD/week), 20 % of sessions
missing at random, staggered switches, period model. Grid: 20-150 people x
10-40 sessions; cost = people x (sessions + 4 enrolment-session equivalents).
:func:`~precisionwear.planning.minimum_design` screens the grid with the
analytic approximation (simulating at most three cells per session count, the
smallest that come within 0.2 of the target) and reports the cheapest cells
whose simulated power reaches 0.8 and whose FPR and bias pass.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import _common as C
from _common import style

NAME = "e16_design_planner"
TITLE = "Simulation-based power and design planning"
OUTPUTS = {
    "e16_design_planner.pdf/.png": "Figure E16: staggered power curves with the analytic approximation; bias and "
                                   "false positives of blocked vs staggered designs under drift; coupling power; "
                                   "simulation vs analytic power; the grant example's design grid.",
    "e16_staggered.csv": "(a) Per design cell: power, FPR, bias, coverage, refusal rate with Monte-Carlo SEs and "
                         "the analytic power (phase_period, staggered).",
    "e16_blocked_vs_staggered.csv": "(b) Per schedule x people x estimator: power, FPR, bias, coverage, refusal and "
                                    "design-warning rates, verdict.",
    "e16_coupling.csv": "(c) Per people x sessions: coupling power, FPR, bias against the attenuated planted slope, "
                        "coverage, analytic power.",
    "e16_analytic.csv": "(d) G-theory R_c and single-channel R_c: mean estimate with MC SE against Spearman-Brown, "
                        "per error variance and design.",
    "e16_grant.csv": "(e) Every simulated cell of the grant search: power, FPR, bias, coverage, analytic power, "
                     "cost, verdict, feasible.",
    "e16_grant_cheapest.csv": "(e) The cheapest feasible designs, cheapest first.",
}

STAGGERED = dict(treatment=0.4, drift=0.05)
DRIFT = dict(drift=1.5, drift_shape="saturating", drift_tau=1.0)
ESTIMATORS = ("phase_period", "phase_linear", "order_adjusted", "prepost")
LABELS = {"phase_period": "multilevel, period", "phase_linear": "multilevel, linear",
          "order_adjusted": "per-person linear", "prepost": "pre/post"}
GRANT = dict(treatment=0.5, treatment_sd=0.5, drift=0.05, drift_sd=0.03)


def part_a(ctx, pl, jobs):
    grid = pl.design_grid(n_subjects=[6, 12] if ctx.quick else [6, 12, 24, 48],
                          n_sessions=[10] if ctx.quick else [10, 20, 40])
    return pl.power_analysis(pl.Scenario(**STAGGERED), grid, "phase_period", n_rep=ctx.n(120, 2), seed=1601,
                             n_jobs=jobs).table


def part_b(ctx, pl, jobs):
    grid = pl.design_grid(n_subjects=[10] if ctx.quick else [10, 30, 90], n_sessions=20,
                          schedule=["blocked", "staggered"])
    return pl.power_analysis(pl.Scenario(treatment=0.5, **DRIFT), grid, list(ESTIMATORS), n_rep=ctx.n(100, 2),
                             seed=1602, n_jobs=jobs).table


def part_c(ctx, pl, jobs):
    grid = pl.design_grid(n_subjects=[5, 10] if ctx.quick else [5, 10, 20, 40],
                          n_sessions=[10] if ctx.quick else [10, 20, 40], schedule="none")
    return pl.power_analysis(pl.Scenario(coupling=0.25), grid, "coupling", n_rep=ctx.n(80, 2), seed=1603,
                             n_jobs=jobs).table


def part_d(ctx, pl, jobs):
    rows = []
    for var_error in (1.0, 4.0):
        sc = pl.Scenario(variance={"var_error": var_error})
        grid = pl.design_grid(n_subjects=[5, 20], n_sessions=10, schedule="none")
        res = pl.power_analysis(sc, grid, "gtheory_rc", n_rep=ctx.n(20, 1), seed=1604, n_jobs=jobs, fast=True)
        sb = pl.rc_expected(sc)
        for (n, s), g in res.replicates.groupby(["n_subjects", "n_sessions"]):
            for col, expected in (("estimate", sb["expected"]), ("Rc_single", sb["rho_single"])):
                m = C.mean_ci(g[col])
                rows.append(dict(var_error=var_error, n_subjects=n, n_sessions=s,
                                 quantity="Rc_31_channels" if col == "estimate" else "Rc_single",
                                 mean=m["mean"], mcse=m["sd"] / np.sqrt(m["n"]) if m["n"] > 1 else np.nan,
                                 spearman_brown=expected, n_rep=m["n"]))
    return pd.DataFrame(rows)


def part_e(ctx, pl, jobs):
    sc = pl.Scenario(**GRANT)
    grid = pl.design_grid(n_subjects=list(range(20, 151, 10)), n_sessions=list(range(10, 41, 5)), missing=0.2)
    if ctx.quick:
        grid = pl.design_grid(n_subjects=[20, 30], n_sessions=[10, 20], missing=0.2)
    best = pl.minimum_design(sc, grid, "phase_period", target_power=0.8, screen_margin=0.2,
                             keep_per_row=2 if ctx.quick else 3, n_rep=ctx.n(100, 2), seed=1605, n_jobs=jobs)
    ev = best.attrs["evaluated"].copy()
    key = ["n_subjects", "n_sessions"]
    ev["feasible"] = ev.set_index(key).index.isin(best.set_index(key).index)
    return best, ev.sort_values(["n_sessions", "n_subjects"]).reset_index(drop=True)


def run(ctx: C.Context) -> dict:
    from precisionwear import planning as pl
    jobs = 1 if ctx.quick else ctx.jobs
    A, B, Cp, D = part_a(ctx, pl, jobs), part_b(ctx, pl, jobs), part_c(ctx, pl, jobs), part_d(ctx, pl, jobs)
    best, G = part_e(ctx, pl, jobs)
    for df, name in ((A, "e16_staggered"), (B, "e16_blocked_vs_staggered"), (Cp, "e16_coupling"),
                     (D, "e16_analytic"), (G, "e16_grant"), (best, "e16_grant_cheapest")):
        ctx.table(df, name)
    plot(ctx, A, B, Cp, G, best)
    return headline(A, B, Cp, D, G, best)


def _agreement(T: pd.DataFrame) -> dict:
    ok = T.dropna(subset=["power", "power_analytic"])
    d = ok["power"] - ok["power_analytic"]
    z = d / ok["power_mcse"].where(ok["power_mcse"] > 0)
    return {"mean_abs_diff": C.r4(d.abs().mean()), "max_abs_diff": C.r4(d.abs().max()),
            "share_within_2_mcse": C.r4((z.abs() <= 2).mean()), "n_cells": len(ok)}


def headline(A, B, Cp, D, G, best) -> dict:
    def cell(T, **kw):
        q = T
        for k, v in kw.items():
            q = q[q[k] == v]
        return q.iloc[0] if len(q) else None

    out = {"a_staggered": {f"N{r.n_subjects}_S{r.n_sessions}": {"power": C.r4(r.power), "mcse": C.r4(r.power_mcse),
                                                                  "analytic": C.r4(r.power_analytic),
                                                                  "fpr": C.r4(r.fpr), "bias": C.r4(r.bias),
                                                                  "coverage": C.r4(r.coverage)}
                           for r in A.itertuples()},
           "a_fpr_pooled": C.r4(A["fpr"].mean()), "a_coverage_pooled": C.r4(A["coverage"].mean())}
    b = {}
    for r in B.itertuples():
        b[f"{r.schedule}/{r.analysis}/N{r.n_subjects}"] = {
            "bias": C.r4(r.bias), "bias_mcse": C.r4(r.bias_mcse), "fpr": C.r4(r.fpr), "coverage": C.r4(r.coverage),
            "refusal_rate": C.r4(r.refusal_rate), "verdict": r.verdict}
    out["b_blocked_vs_staggered_planted_0.5"] = b
    out["c_coupling"] = {f"N{r.n_subjects}_S{r.n_sessions}": {"power": C.r4(r.power), "analytic": C.r4(r.power_analytic),
                                                              "fpr": C.r4(r.fpr), "bias": C.r4(r.bias),
                                                              "coverage": C.r4(r.coverage)} for r in Cp.itertuples()}
    out["c_planted_slope"] = C.r4(Cp["truth"].iloc[0])
    out["d_power_vs_analytic"] = {"staggered_period": _agreement(A), "coupling": _agreement(Cp)}
    out["d_gtheory_vs_spearman_brown"] = [
        {"var_error": r.var_error, "N": int(r.n_subjects), "quantity": r.quantity, "mean": C.r4(r.mean),
         "mcse": C.r4(r.mcse), "spearman_brown": C.r4(r.spearman_brown)} for r in D.itertuples()]
    out["e_grant_cheapest"] = [{"N": int(r.n_subjects), "sessions": int(r.n_sessions), "cost": C.r4(r.cost),
                                "power": C.r4(r.power), "mcse": C.r4(r.power_mcse),
                                "analytic": C.r4(r.power_analytic), "fpr": C.r4(r.fpr), "verdict": r.verdict}
                               for r in best.head(5).itertuples()]
    out["e_cells_simulated"] = len(G)
    blocked = cell(B, schedule="blocked", analysis="phase_period")
    out["b_blocked_period_refusal_rate"] = C.r4(blocked.refusal_rate) if blocked is not None else None
    return out


def plot(ctx, A, B, Cp, G, best) -> None:
    from matplotlib.lines import Line2D
    from precisionwear.planning import plot_power
    fig, axes = style.figure(2, 3, height=5.0)

    ax = axes[0]
    plot_power(A, x="n_subjects", hue="n_sessions", ax=ax)
    ax.set_xscale("log", base=2)
    ax.set_xticks(sorted(A["n_subjects"].unique()), [str(v) for v in sorted(A["n_subjects"].unique())])
    ax.set_title("Staggered: power (dashed: analytic)")
    ax.legend(title=None, fontsize=6)

    for ax, col, title in ((axes[1], "bias", "Bias under curved drift (planted 0.5)"),
                           (axes[2], "fpr", "False positives under curved drift")):
        for j, est in enumerate(ESTIMATORS):
            for sched, ls, mk in (("blocked", "-", "o"), ("staggered", "--", "s")):
                q = B[(B.analysis == est) & (B.schedule == sched)].sort_values("n_subjects")
                refused = q["verdict"] == "refused"
                if refused.any():
                    ax.plot(q.loc[refused, "n_subjects"], np.zeros(int(refused.sum())), "x", color=style.SERIES[j],
                            ms=5)
                q = q[~refused]
                if not len(q):
                    continue
                y, se = q[col].to_numpy(float), q[f"{col}_mcse"].to_numpy(float)
                ax.errorbar(q["n_subjects"], y, yerr=1.96 * np.nan_to_num(se), color=style.SERIES[j], ls=ls,
                            marker=mk, ms=3, mfc="white" if sched == "staggered" else None, elinewidth=0.7)
        ax.set_xscale("log")
        ns = sorted(B["n_subjects"].unique())
        ax.set_xticks(ns, [str(v) for v in ns])
        ax.minorticks_off()
        ax.set_xlabel("n subjects")
        ax.set_ylabel(col)
        ax.set_title(title)
        if col == "fpr":
            style.nominal(ax, 0.05)
            ax.set_ylim(-0.03, 1.03)
        else:
            ax.axhline(0, color=style.TRUTH, ls="--", lw=0.8)
    handles = [Line2D([], [], color=style.SERIES[j], lw=1.2, label=LABELS[e]) for j, e in enumerate(ESTIMATORS)]
    handles += [Line2D([], [], color=style.INK_SECONDARY, marker="o", ls="-", ms=3, label="blocked"),
                Line2D([], [], color=style.INK_SECONDARY, marker="s", ls="--", mfc="white", ms=3, label="staggered"),
                Line2D([], [], color=style.INK_SECONDARY, marker="x", lw=0, ms=4, label="refused")]
    fig.legend(handles=handles, loc="outside upper center", ncol=7, fontsize=6)

    ax = axes[3]
    plot_power(Cp, x="n_sessions", hue="n_subjects", ax=ax)
    ax.set_title("Coupling: power (dashed: analytic)")
    ax.legend(fontsize=6)

    ax = axes[4]
    for j, (T, lab) in enumerate(((A, "staggered treatment"), (Cp, "coupling"))):
        ok = T.dropna(subset=["power", "power_analytic"])
        ax.errorbar(ok["power_analytic"], ok["power"], yerr=1.96 * ok["power_mcse"].fillna(0), fmt="o", ms=3,
                    color=style.SERIES[j], elinewidth=0.7, label=lab)
    style.identity(ax, -0.02, 1.02)
    ax.set_xlabel("analytic power")
    ax.set_ylabel("simulated power")
    ax.set_title("Simulation vs closed form")
    ax.legend(fontsize=6)

    ax = axes[5]
    sc = ax.scatter(G["n_subjects"], G["n_sessions"], c=G["power"], cmap="viridis", vmin=0, vmax=1, s=22,
                    edgecolors=np.where(G["feasible"], style.INK, "none"), linewidths=0.8)
    if len(best):
        b = best.iloc[0]
        ax.scatter([b["n_subjects"]], [b["n_sessions"]], marker="*", s=90, color=style.SERIES[1], zorder=3,
                   label=f"cheapest: N = {int(b['n_subjects'])} x {int(b['n_sessions'])} sessions")
        ax.legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.2), scatterpoints=1)
    fig.colorbar(sc, ax=ax, label="simulated power", shrink=0.8)
    ax.set_xlabel("n subjects")
    ax.set_ylabel("sessions per person")
    ax.set_title("Grant: 0.5 SD, 80 % power")
    ax.set_ylim(G["n_sessions"].min() - 3, G["n_sessions"].max() + 3)
    style.label_panels(axes)
    ctx.figure(fig, NAME)


if __name__ == "__main__":
    C.main(__import__(__name__))
