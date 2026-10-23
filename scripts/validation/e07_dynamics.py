"""E7. Person-specific and multilevel VAR: coefficient error, interval coverage, edge tests, Nickell bias.

Design
------
Series come from :func:`helpers_dynamics.simulate_var` and
:func:`helpers_dynamics.simulate_panel`.

(a, b) One person, the three-variable chain ``A3`` (autoregressions 0.4,
0.3, 0.2; cross-lags 0.3 and -0.3; four zero edges), T = 20-200 steps.
:func:`~precisionwear.dynamics.fit_var`: RMSE of the nine coefficients and
the mean autoregressive bias against the Kendall approximation
``-(1 + 3a) / T``; coverage of the analytic 95% interval (coef +/- t SE) and
of the residual-bootstrap percentile interval
(:func:`~precisionwear.dynamics.bootstrap_var`, 300 draws), over all nine
coefficients.

(c) Edge false positives. Two independent AR(1) series with autoregression
0, 0.3, 0.6 or 0.9 (no cross edge), T = 30 and 60: share of the two
cross edges with p < .05 from :func:`~precisionwear.dynamics.granger_tests`,
analytic F test versus the circular-shift surrogate null.

(d) Multilevel VAR group recovery. 10, 20 or 40 people, T = 30, person
matrices ``A3 + N(0, 0.1^2)``; :func:`~precisionwear.dynamics.fit_mlvar`
(independent random effects): RMSE of the fixed network against ``A3`` and
coverage of fixed +/- 1.96 SE, separately for autoregressions (which carry
the Nickell bias of panel e) and cross-lags.

(e) Nickell bias. 20 people with the same A3, T = 10-100: bias of the fixed
autoregressions against ``-(1 + a) / (T - 1)``.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats

import _common as C
from _common import style

NAME = "e07_dynamics"
TITLE = "Person-specific and multilevel dynamics"
OUTPUTS = {
    "e07_dynamics.pdf/.png": "Figure E7: VAR coefficient error and CI coverage vs T, Kendall bias, edge false-positive "
                             "rate (analytic vs surrogate) vs autocorrelation, multilevel VAR recovery, Nickell bias, "
                             "coefficient estimates vs planted at T = 30.",
    "e07_var.csv": "Per replicate: T, coefficient RMSE, mean autoregressive bias, analytic and bootstrap coverage, "
                   "the nine estimated coefficients a<target><source>.",
    "e07_edges.csv": "Per replicate: T, autoregression, method, number of cross edges with p < .05 (of 2).",
    "e07_mlvar.csv": "Per replicate: n_persons, T, fixed-effect RMSE, coverage (all, autoregressive, cross-lagged), "
                     "mean autoregressive bias and its Nickell approximation.",
}


def var_one(arg) -> dict:
    from helpers_dynamics import A3, simulate_var
    from precisionwear.dynamics import bootstrap_var, fit_var
    T, seed = arg
    rng = np.random.default_rng(seed)
    f = fit_var(simulate_var(A3, T, rng))
    A = f.coefs[0]
    t = stats.t.ppf(0.975, f.df_resid)
    an = np.abs(A - A3) <= t * f.se[0]
    b = bootstrap_var(f, 300, rng=seed)
    bs = (b.lower[0] <= A3) & (A3 <= b.upper[0])
    return dict(T=T, seed=seed, rmse=float(np.sqrt(np.mean((A - A3) ** 2))),
                ar_bias=float(np.mean(np.diag(A) - np.diag(A3))), cover_analytic=float(an.mean()),
                cover_bootstrap=float(bs.mean()),
                **{f"a{i}{j}": float(A[i, j]) for i in range(3) for j in range(3)})


def edge_one(arg) -> list[dict]:
    from helpers_dynamics import simulate_var
    from precisionwear.dynamics import fit_var, granger_tests
    T, a, seed = arg
    rng = np.random.default_rng(seed)
    f = fit_var(simulate_var(np.diag([a, a]), T, rng))
    rows = []
    for method in ("analytic", "surrogate"):
        g = granger_tests(f, method=method, rng=seed)
        cross = g[g["source"] != g["target"]]
        rows.append(dict(T=T, a=a, seed=seed, method=method, n_sig=int((cross["p"] < 0.05).sum()), n=len(cross)))
    return rows


def mlvar_one(arg) -> dict:
    from helpers_dynamics import A3, simulate_panel
    from precisionwear.dynamics import fit_mlvar
    n, T, sd, seed = arg
    rng = np.random.default_rng(seed)
    panel, _, _ = simulate_panel(A3, n, T, rng, sd=sd, mean_sd=1.0)
    m = fit_mlvar(panel, correlated=False)
    cover = np.abs(m.fixed - A3) <= 1.96 * m.fixed_se
    diag = np.eye(3, dtype=bool)
    return dict(n_persons=n, T=T, sd=sd, seed=seed, rmse=float(np.sqrt(np.mean((m.fixed - A3) ** 2))),
                coverage=float(cover.mean()), coverage_autoregressive=float(cover[diag].mean()),
                coverage_cross=float(cover[~diag].mean()), ar_bias=float(np.mean(np.diag(m.fixed) - np.diag(A3))),
                ar_bias_theory=float(np.mean(-(1 + np.diag(A3)) / (T - 1))))


def run(ctx: C.Context) -> dict:
    Ts = (20, 30, 50, 100, 200)
    V = pd.DataFrame(ctx.map(var_one, [(T, 50_000 + 1000 * T + i) for T in Ts for i in range(ctx.n(400, 8))],
                             chunksize=16))
    ctx.table(V, "e07_var")
    E = pd.DataFrame([r for rows in ctx.map(edge_one, [(T, a, 60_000 + 10_000 * j + 1000 * int(10 * a) + i)
                                                       for j, T in enumerate((30, 60)) for a in (0.0, 0.3, 0.6, 0.9)
                                                       for i in range(ctx.n(400, 8))], chunksize=16) for r in rows])
    ctx.table(E, "e07_edges")
    jobs = [(n, 30, 0.1, 70_000 + 1000 * n + i) for n in (10, 20, 40) for i in range(ctx.n(60, 3))]
    jobs += [(20, T, 0.0, 80_000 + 1000 * T + i) for T in (10, 20, 30, 50, 100) for i in range(ctx.n(60, 3))]
    M = pd.DataFrame(ctx.map(mlvar_one, jobs, chunksize=2))
    ctx.table(M, "e07_mlvar")
    plot(ctx, V, E, M)

    v = V.groupby("T").mean()
    er = E.groupby(["T", "a", "method"]).apply(lambda g: g["n_sig"].sum() / g["n"].sum(), include_groups=False)
    grp = M[M.sd > 0].groupby("n_persons").mean()
    nk = M[M.sd == 0].groupby("T").mean()
    return {"var_rmse_by_T": {int(t): C.r4(x) for t, x in v["rmse"].items()},
            "var_ar_bias_by_T": {int(t): C.r4(x) for t, x in v["ar_bias"].items()},
            "kendall_theory_by_T": {int(t): C.r4(-np.mean(1 + 3 * np.array([0.4, 0.3, 0.2])) / t) for t in Ts},
            "coverage_analytic_by_T": {int(t): C.r4(x) for t, x in v["cover_analytic"].items()},
            "coverage_bootstrap_by_T": {int(t): C.r4(x) for t, x in v["cover_bootstrap"].items()},
            "edge_fpr": {f"T={T},a={a}": {m: C.r4(er[(T, a, m)]) for m in ("analytic", "surrogate")}
                         for T in (30, 60) for a in (0.0, 0.3, 0.6, 0.9)},
            "mlvar_rmse_by_people": {int(n): C.r4(x) for n, x in grp["rmse"].items()},
            "mlvar_coverage_by_people": {int(n): C.r4(x) for n, x in grp["coverage"].items()},
            "mlvar_coverage_autoregressive_by_people": {int(n): C.r4(x) for n, x in grp["coverage_autoregressive"].items()},
            "mlvar_coverage_cross_lagged_by_people": {int(n): C.r4(x) for n, x in grp["coverage_cross"].items()},
            "nickell_bias_by_T": {int(t): C.r4(x) for t, x in nk["ar_bias"].items()},
            "nickell_theory_by_T": {int(t): C.r4(x) for t, x in nk["ar_bias_theory"].items()}}


def _line(ax, x, s, color, label, marker="o", **kw):
    m = s.mean()
    sem = s.std() / np.sqrt(s.count())
    ax.errorbar(x, m, yerr=1.96 * sem, color=color, marker=marker, ms=3, label=label, **kw)


def plot(ctx, V, E, M) -> None:
    fig, axes = style.figure(2, 3, height=4.6)
    Ts = sorted(V["T"].unique())
    g = V.groupby("T")
    ax = axes[0]
    _line(ax, Ts, g["rmse"], style.SERIES[0], "RMSE, 9 coefficients")
    _line(ax, Ts, g["ar_bias"], style.SERIES[1], "autoregression bias")
    tt = np.linspace(min(Ts), max(Ts), 100)
    ax.plot(tt, -np.mean(1 + 3 * np.array([0.4, 0.3, 0.2])) / tt, color=style.TRUTH, ls="--", lw=0.8,
            label="Kendall -(1+3a)/T")
    ax.axhline(0, color=style.INK_MUTED, lw=0.6)
    ax.set_xscale("log")
    ax.set_xticks(Ts, [str(t) for t in Ts])
    ax.minorticks_off()
    ax.set_xlabel("time points (T)")
    ax.set_ylabel("error")
    ax.set_title("VAR(1) error vs T")
    ax.legend(loc="upper right", fontsize=5.5)

    ax = axes[1]
    _line(ax, Ts, g["cover_analytic"], style.SERIES[0], "analytic t interval")
    _line(ax, Ts, g["cover_bootstrap"], style.SERIES[1], "residual bootstrap")
    style.nominal(ax, 0.95, label="nominal 95%")
    ax.set_xscale("log")
    ax.set_xticks(Ts, [str(t) for t in Ts])
    ax.minorticks_off()
    ax.set_ylim(0.75, 1.0)
    ax.set_xlabel("time points (T)")
    ax.set_ylabel("coverage of 95% interval")
    ax.set_title("Interval coverage")
    ax.legend(loc="lower right", fontsize=5.5)

    ax = axes[2]
    for j, (T, ls) in enumerate(((30, "-"), (60, ":"))):
        for k, m in enumerate(("analytic", "surrogate")):
            q = E[(E["T"] == T) & (E["method"] == m)].groupby("a")
            a = np.array(sorted(E["a"].unique()))
            k_ = q["n_sig"].sum().reindex(a).to_numpy()
            n_ = q["n"].sum().reindex(a).to_numpy()
            lo, hi = C.wilson(k_, n_)
            r = k_ / n_
            ax.errorbar(a + (2 * j + k - 1.5) * 0.012, r, yerr=C.yerr(r, lo, hi), color=style.SERIES[k], ls=ls,
                        marker="o" if j == 0 else "s", ms=3, mfc=None if j == 0 else "white",
                        label=f"{m}, T = {T}")
    style.nominal(ax, 0.05)
    ax.set_xlabel("autoregression of both series")
    ax.set_ylabel("P(p < .05), null cross edge")
    ax.set_title("Edge false positives")
    ax.legend(loc="upper left", fontsize=5.2)

    ax = axes[3]
    q = M[M.sd > 0].groupby("n_persons")
    ns = sorted(q.groups)
    _line(ax, ns, q["rmse"], style.SERIES[0], "fixed-effect RMSE")
    _line(ax, ns, q["coverage_cross"], style.SERIES[1], "coverage, cross-lags")
    _line(ax, ns, q["coverage_autoregressive"], style.SERIES[2], "coverage, autoregressions")
    style.nominal(ax, 0.95)
    ax.set_xticks(ns)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("people (T = 30)")
    ax.set_ylabel("RMSE / coverage")
    ax.set_title("Multilevel VAR")
    ax.legend(loc="center right", fontsize=5.5)

    ax = axes[4]
    q = M[M.sd == 0].groupby("T")
    Tm = sorted(q.groups)
    _line(ax, Tm, q["ar_bias"], style.SERIES[0], "fixed autoregression bias")
    tt = np.linspace(min(Tm), max(Tm), 100)
    ax.plot(tt, -np.mean(1 + np.array([0.4, 0.3, 0.2])) / (tt - 1), color=style.TRUTH, ls="--", lw=0.8,
            label="Nickell -(1+a)/(T-1)")
    ax.axhline(0, color=style.INK_MUTED, lw=0.6)
    ax.set_xscale("log")
    ax.set_xticks(Tm, [str(t) for t in Tm])
    ax.minorticks_off()
    ax.set_xlabel("time points (T), 20 people")
    ax.set_ylabel("bias")
    ax.set_title("Nickell bias")
    ax.legend(loc="lower right", fontsize=5.5)
    from helpers_dynamics import A3
    ax = axes[5]
    q = V[V["T"] == 30]
    labels = [f"{i}←{j}" for i in range(3) for j in range(3)]
    data = [q[f"a{i}{j}"] for i in range(3) for j in range(3)]
    bp = ax.boxplot(data, positions=range(9), widths=0.55, whis=(5, 95), showfliers=False, patch_artist=True,
                    medianprops=dict(color=style.SERIES[0], lw=1.2), whiskerprops=dict(color=style.INK_MUTED, lw=0.6),
                    capprops=dict(color=style.INK_MUTED, lw=0.6))
    for b in bp["boxes"]:
        b.set(facecolor=style.SERIES[0], alpha=0.3, edgecolor="none")
    ax.scatter(range(9), A3.ravel(), marker="_", s=150, color=style.TRUTH, zorder=3, label="planted")
    ax.set_xticks(range(9), labels, fontsize=6)
    ax.set_xlabel("coefficient (target ← source)")
    ax.set_ylabel("estimate, T = 30 (5-95% whiskers)")
    ax.set_title("Coefficients at T = 30")
    ax.legend(loc="upper right", fontsize=5.5)
    style.label_panels(axes)
    ctx.figure(fig, NAME)


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        C.main(__import__(__name__))
