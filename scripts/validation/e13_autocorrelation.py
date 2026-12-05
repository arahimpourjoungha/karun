"""E13. Serially correlated residuals at irregular session spacing: independent versus CAR(1) mixed models.

Design
------
A focused generator (the study simulator has no residual-autocorrelation
knob): 10 people x 30 sessions at irregular calendar times, gaps between
sessions of 1 day (60%), 2 (20%), 3 (10%) or 7 days (10%), mean 2.0. Within
each person, session residuals follow a stationary continuous-time AR(1)
in days (Jones 1993), ``corr(e_s, e_t) = rho^|t_s - t_t|`` with unit
variance, rho in {0, 0.3, 0.6, 0.8} (the correlation at a one-day gap).
Each person also has a random intercept of variance 0.5.

(a) Within-person coupling. ``x`` is itself slowly varying: a person mean
(variance 1) plus a CAR(1) series with the same rho; ``y = u + bW (x - xbar_i)
+ e``, bW = 0 (null) or 0.25 (effect). Fitted as ``y ~ x_within + x_between
+ (1 | subject)``.

(b) Treatment effect. Staggered switches: each person's treatment starts at a
session drawn uniformly from 8..22; ``y = u + d treated + e``, d = 0 (null) or
0.5 (effect); no drift, so the model ``y ~ treated + (1 | subject)`` is
correctly specified for the mean.

Every data set is fitted by :func:`~precisionwear.longitudinal.fit_named` three
ways: independent residuals (``iid``, the package default), discrete AR(1) on
the session position (``ar1``, ignores the gaps) and continuous-time AR(1) on
elapsed days (``car1``, the true structure), all by REML with the package's
between-within df. Reported: false-positive rate (null) and power (effect) of
the fixed effect at p < .05, 95% CI coverage with the model's own SE and df,
the estimated rho against the planted one, and the rejection rate of the
likelihood-ratio test of rho = 0.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

import _common as C
from _common import style

NAME = "e13_autocorrelation"
TITLE = "Serially correlated residuals with irregular spacing"
OUTPUTS = {
    "e13_autocorrelation.pdf/.png": "Figure E13: an example person's irregular series, false-positive rates of the "
                                    "coupling and treatment effects by rho and residual model, CI coverage, rho "
                                    "recovery and power.",
    "e13_fits.csv": "Per replicate x analysis x scenario x model: planted rho and effect, estimate, SE, df, p, "
                    "coverage flag, estimated rho, likelihood-ratio p of rho = 0.",
    "e13_summary.csv": "Per analysis x scenario x rho x model: rejection rate (Wilson CI), coverage, bias, mean "
                       "estimated rho, LR-test rejection rate.",
}

RHOS = (0.0, 0.3, 0.6, 0.8)
MODELS = ("iid", "ar1", "car1")
GAPS, GAP_P = np.array([1, 2, 3, 7]), np.array([0.6, 0.2, 0.1, 0.1])
N_SUBJECTS, N_SESSIONS = 10, 30
EFFECTS = {"coupling": 0.25, "treatment": 0.5}
TERM = {"coupling": "x_within", "treatment": "treated"}


def car1(rng: np.random.Generator, t: np.ndarray, rho: float) -> np.ndarray:
    """Stationary unit-variance CAR(1) noise at times ``t``: an exact AR recursion with step rho^gap."""
    e = np.empty(t.size)
    e[0] = rng.normal()
    for j in range(1, t.size):
        a = rho ** (t[j] - t[j - 1])
        e[j] = a * e[j - 1] + np.sqrt(1 - a * a) * rng.normal()
    return e


def panel(rng: np.random.Generator, rho: float, analysis: str, effect: float) -> pd.DataFrame:
    """One simulated study of the given analysis (module docstring)."""
    rows = []
    for i in range(N_SUBJECTS):
        t = np.concatenate([[0.0], np.cumsum(rng.choice(GAPS, N_SESSIONS - 1, p=GAP_P))]).astype(float)
        u = rng.normal(0, np.sqrt(0.5))
        if analysis == "coupling":
            x = rng.normal() + car1(rng, t, rho)
            pred = x - x.mean()
        else:
            x = (np.arange(N_SESSIONS) >= rng.integers(8, 23)).astype(float)
            pred = x
        rows.append(pd.DataFrame(dict(subject=f"s{i:02d}", days=t, x=x, y=u + effect * pred + car1(rng, t, rho))))
    d = pd.concat(rows, ignore_index=True)
    xbar = d.groupby("subject")["x"].transform("mean")
    return d.assign(x_within=d["x"] - xbar, x_between=xbar - xbar.groupby(d["subject"]).first().mean(),
                    treated=d["x"])


def one(arg) -> list[dict]:
    from precisionwear.longitudinal import fit_named
    analysis, scenario, rho, seed = arg
    rng = np.random.default_rng(seed)
    effect = EFFECTS[analysis] if scenario == "effect" else 0.0
    d = panel(rng, rho, analysis, effect)
    fixed = ["x_within", "x_between"] if analysis == "coupling" else ["treated"]
    out = []
    for model in MODELS:
        f = fit_named(d, "y", fixed, group="subject", residual=model, time=None if model == "iid" else "days")
        c = f.coef(TERM[analysis])
        half = stats.t.ppf(0.975, c["df"]) * c["se"]
        out.append(dict(analysis=analysis, scenario=scenario, rho=rho, seed=seed, model=model, planted=effect,
                        estimate=c["estimate"], se=c["se"], df=c["df"], p=c["p"],
                        covered=abs(c["estimate"] - effect) <= half, rho_hat=f.rho,
                        p_lrt=f.lrt["p"] if f.lrt else np.nan))
    return out


def summary(F: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (a, sc, rho, m), g in F.groupby(["analysis", "scenario", "rho", "model"], sort=True):
        r = C.rate(g["p"] < 0.05)
        rows.append(dict(analysis=a, scenario=sc, rho=rho, model=m, n=len(g), reject=r["rate"], reject_lo=r["lo"],
                         reject_hi=r["hi"], coverage=g["covered"].mean(), bias=(g["estimate"] - g["planted"]).mean(),
                         rho_hat=g["rho_hat"].mean(), rho_hat_sd=g["rho_hat"].std(),
                         lrt_reject=(g["p_lrt"] < 0.05).mean() if g["p_lrt"].notna().any() else np.nan,
                         se_ratio=g["se"].mean() / g["estimate"].std()))
    return pd.DataFrame(rows)


def run(ctx: C.Context) -> dict:
    reps = ctx.n(400, 4)
    jobs = [(a, sc, rho, 130_000 + 100_000 * ia + 10_000 * isc + 1000 * ir + i)
            for ia, a in enumerate(EFFECTS) for isc, sc in enumerate(("null", "effect"))
            for ir, rho in enumerate(RHOS) for i in range(reps)]
    F = pd.DataFrame([r for rows in ctx.map(one, jobs, chunksize=4) for r in rows])
    ctx.table(F, "e13_fits")
    S = summary(F)
    ctx.table(S, "e13_summary")
    plot(ctx, S)

    def pick(a, sc, col):
        q = S[(S.analysis == a) & (S.scenario == sc)]
        return {f"rho={rho}": {m: C.r4(q[(q.rho == rho) & (q.model == m)][col].iloc[0]) for m in MODELS}
                for rho in RHOS}

    out = {"planted": {"rho": list(RHOS), "coupling_effect": EFFECTS["coupling"],
                       "treatment_effect": EFFECTS["treatment"], "n_subjects": N_SUBJECTS,
                       "n_sessions": N_SESSIONS, "mean_gap_days": C.r4(GAPS @ GAP_P)}}
    for a in EFFECTS:
        out[a] = {"false_positive_rate": pick(a, "null", "reject"), "coverage_null": pick(a, "null", "coverage"),
                  "coverage_effect": pick(a, "effect", "coverage"), "power": pick(a, "effect", "reject"),
                  "rho_hat_mean": pick(a, "null", "rho_hat"), "lrt_rejection": pick(a, "null", "lrt_reject")}
    return out


LABEL = {"iid": "independent", "ar1": "AR(1), session position", "car1": "CAR(1), elapsed days"}


def plot(ctx: C.Context, S: pd.DataFrame) -> None:
    fig, axes = style.figure(2, 3, height=4.6)
    ax = axes[0]
    rng = np.random.default_rng(5)
    t = np.concatenate([[0.0], np.cumsum(rng.choice(GAPS, N_SESSIONS - 1, p=GAP_P))])
    for j, rho in enumerate((0.0, 0.8)):
        ax.plot(t, car1(rng, t, rho) + 4.5 * j, marker="o", ms=2.2, lw=0.8, color=style.SERIES[j],
                label=f"ρ = {rho}")
    ax.set_xlabel("day")
    ax.set_ylabel("residual (offset)")
    ax.set_title("One person, irregular sessions")
    ax.legend(loc="lower right", fontsize=5.5, ncols=2)
    x = np.arange(len(RHOS))
    width = 0.26

    def bars(ax, a, sc, col, ylab, title, nominal):
        q = S[(S.analysis == a) & (S.scenario == sc)]
        for j, m in enumerate(MODELS):
            g = q[q.model == m].set_index("rho").reindex(RHOS)
            xx = x + (j - 1) * width
            if col == "reject":
                ax.bar(xx, g[col], width=width * 0.92, color=style.SERIES[j], label=LABEL[m])
                ax.errorbar(xx, g[col], yerr=C.yerr(g[col], g["reject_lo"], g["reject_hi"]), color=style.INK,
                            lw=0, elinewidth=0.7)
            else:
                ax.plot(xx, g[col], marker="o", ms=3.2, lw=0, color=style.SERIES[j], label=LABEL[m])
        if nominal is not None:
            style.nominal(ax, nominal)
        ax.set_xticks(x, [str(r) for r in RHOS])
        ax.set_xlabel("planted ρ (one-day correlation)")
        ax.set_ylabel(ylab)
        ax.set_title(title)

    bars(axes[1], "coupling", "null", "reject", "P(p < .05), effect = 0", "Coupling: false positives", 0.05)
    bars(axes[2], "treatment", "null", "reject", "P(p < .05), effect = 0", "Treatment: false positives", 0.05)
    axes[2].legend(loc="upper left", fontsize=5.5)
    ax = axes[3]
    for k, (a, mk) in enumerate((("coupling", "o"), ("treatment", "s"))):
        q = S[(S.analysis == a) & (S.scenario == "effect")]
        for j, m in enumerate(MODELS):
            g = q[q.model == m].set_index("rho").reindex(RHOS)
            ax.plot(x + (j - 1) * width, g["coverage"], marker=mk, ms=3.2, lw=0, color=style.SERIES[j],
                    mfc="white" if k else None, label=a if j == 0 else None)
    style.nominal(ax, 0.95)
    ax.set_xticks(x, [str(r) for r in RHOS])
    ax.set_xlabel("planted ρ (one-day correlation)")
    ax.set_ylabel("95% CI coverage (effect planted)")
    ax.set_title("Coverage")
    ax.legend(loc="lower left", fontsize=5.5)
    ax = axes[4]
    q = S[(S.analysis == "treatment") & (S.scenario == "null")]
    for j, m in enumerate(("ar1", "car1"), start=1):
        g = q[q.model == m].set_index("rho").reindex(RHOS)
        ax.errorbar(np.array(RHOS) + (j - 1.5) * 0.02, g["rho_hat"], yerr=g["rho_hat_sd"], marker="o", ms=3.2,
                    lw=0, elinewidth=0.8, color=style.SERIES[j], label=LABEL[m])
    style.identity(ax, -0.05, 0.9)
    ax.set_xlabel("planted ρ")
    ax.set_ylabel("estimated ρ (mean ± SD)")
    ax.set_title("ρ recovery")
    ax.legend(loc="upper left", fontsize=5.5)
    bars(axes[5], "treatment", "effect", "reject", "P(p < .05), effect = 0.5", "Treatment: power", None)
    style.label_panels(axes)
    ctx.figure(fig, NAME)


if __name__ == "__main__":
    C.main(__import__(__name__))
