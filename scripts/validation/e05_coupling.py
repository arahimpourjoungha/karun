"""E5. Within- versus between-person coupling, lagged coupling and phase moderation.

Design
------
Session features are generated with exactly known within- and between-person
slopes and wrapped in a Study by :func:`helpers_longitudinal.feature_study`
(features ``ema:x`` and ``fnirs:y``, daily sessions numbered in order):

    x_it = mu_i + z_it,            mu_i ~ N(0, var_mu),  z_it ~ N(0, 1)
    y_it = a_i + (bW + v_i) z_it + bB mu_i + e_it,       a_i ~ N(0, 0.5), v_i ~ N(0, tau^2), e ~ N(0, 1)

so the person-mean-centred model's within slope is bW and its between slope
bB, while a pooled regression of y on x estimates the variance-weighted mix
``(bW + bB var_mu) / (1 + var_mu)``.

(a, b) Ecological fallacy: bW = -0.5, bB = +0.8, var_mu = 2, tau = 0; 20
people x 15 sessions. Pooled OLS (computed directly), and bW, bB from
:func:`~precisionwear.coupling.coupling`, against the planted values, with the
coverage of their 95% Wald intervals. The between slope is estimated from
observed person means, whose sampling error attenuates it and mixes in bW:
it converges to ``(bB var_mu + bW / k) / (var_mu + 1 / k)`` (0.758 here), not
to 0.8, and both are reported.

(c) False positives of the within effect: bW = 0 with a strong between
effect (bB = 0.8) and person-specific slopes of SD tau = 0 or 0.3 around zero;
10 people x 15 sessions. ``p_within < 0.05`` from the default model (random
slope, 3+ people) and from a random-intercept-only model, and the pooled
regression's p.

(d) Lagged coupling: x i.i.d. per session, ``y_t = 0.5 x_(t-L) + e``, L = 2,
8 people x 20 sessions with 10% of sessions missing at random (pairs must be
exactly L sessions apart). :func:`~precisionwear.coupling.lagged_coupling`
for lags -3..3; planted r is 0.5 / sqrt(1.25) = 0.447 at lag 2 and 0
elsewhere.

(e) Phase moderation: 8 people x 20 sessions, sessions 11-20 'treatment'; the
within slope is 0.2 at baseline and 0.6 in treatment (interaction 0.4), or
0.4 in both (null), and treatment also shifts both features' levels by 1 (a
shift that would pose as coupling if phases were not centred separately).
:func:`~precisionwear.coupling.phase_moderation` interaction against planted.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

import _common as C
from _common import style

NAME = "e05_coupling"
TITLE = "Within- and between-person coupling"
OUTPUTS = {
    "e05_coupling.pdf/.png": "Figure E5: ecological-fallacy example, pooled/within/between estimates vs planted, "
                             "within-effect false-positive rates, lagged coupling profile, phase moderation "
                             "estimates and null p-value calibration.",
    "e05_fallacy.csv": "Per replicate: pooled OLS slope, within and between estimates with SEs and coverage flags, "
                       "planted values.",
    "e05_fpr.csv": "Per replicate under bW = 0: tau, p of the default (random slope) model, of the random-intercept "
                   "model and of pooled OLS.",
    "e05_lagged.csv": "Per replicate x lag: r, p, n_pairs; planted r.",
    "e05_phase.csv": "Per replicate: scenario (effect/null), interaction estimate, SE, p, Fisher z p, planted "
                     "interaction.",
}

BW, BB, VAR_MU = -0.5, 0.8, 2.0
POOLED = (BW + BB * VAR_MU) / (1 + VAR_MU)
K_FALLACY = 15
MANIFEST = (BB * VAR_MU + BW / K_FALLACY) / (VAR_MU + 1 / K_FALLACY)
"""What the between slope converges to when observed person means stand in for the true ones: the sampling
error of a k-session mean attenuates bB and mixes in bW (the manifest-mean bias)."""


def coupled(rng, n, k, bW, bB, var_mu=1.0, tau=0.0):
    mu = rng.normal(0, np.sqrt(var_mu), (n, 1))
    z = rng.normal(size=(n, k))
    y = rng.normal(0, np.sqrt(0.5), (n, 1)) + (bW + tau * rng.normal(size=(n, 1))) * z + bB * mu \
        + rng.normal(size=(n, k))
    return mu + z, y


def study(x, y, **kw):
    from helpers_longitudinal import feature_study
    return feature_study({"ema:x": x, "fnirs:y": y}, **kw)


def pooled(x, y):
    r = stats.linregress(x.ravel(), y.ravel())
    return r.slope, r.pvalue


def fallacy(seed: int) -> dict:
    from precisionwear.coupling import coupling
    rng = np.random.default_rng(seed)
    x, y = coupled(rng, 20, K_FALLACY, BW, BB, VAR_MU)
    t = coupling(study(x, y), "fnirs:y", "ema:x").table.iloc[0]
    out = dict(seed=seed, pooled=pooled(x, y)[0], within=t["beta_within"], se_within=t["se_within"],
               between=t["beta_between"], se_between=t["se_between"], planted_within=BW, planted_between=BB,
               planted_pooled=POOLED, expected_between_manifest=MANIFEST)
    out["cover_within"] = abs(out["within"] - BW) <= 1.96 * out["se_within"]
    out["cover_between"] = abs(out["between"] - BB) <= 1.96 * out["se_between"]
    out["cover_between_manifest"] = abs(out["between"] - MANIFEST) <= 1.96 * out["se_between"]
    return out


def fpr(arg) -> dict:
    from precisionwear.coupling import coupling
    tau, seed = arg
    rng = np.random.default_rng(seed)
    x, y = coupled(rng, 10, 15, 0.0, BB, 1.0, tau)
    st = study(x, y)
    p_rs = coupling(st, "fnirs:y", "ema:x").table["p_within"].iloc[0]
    p_ri = coupling(st, "fnirs:y", "ema:x", random_slope=False).table["p_within"].iloc[0]
    return dict(seed=seed, tau=tau, p_random_slope=p_rs, p_intercept_only=p_ri, p_pooled=pooled(x, y)[1])


def lagged(seed: int) -> pd.DataFrame:
    from precisionwear.coupling import lagged_coupling
    rng = np.random.default_rng(seed)
    n, k, L, b = 8, 20, 2, 0.5
    xs = rng.normal(size=(n, k + L))
    x, y = xs[:, L:], b * xs[:, :-L] + rng.normal(size=(n, k))
    drop = {f"s{i + 1:02d}": list(np.flatnonzero(rng.random(k) < 0.1) + 1) for i in range(n)}
    out = lagged_coupling(study(x, y, drop=drop), "ema:x", "fnirs:y", max_lag=3)
    return out.assign(seed=seed, planted=np.where(out["lag"] == L, b / np.sqrt(1 + b * b), 0.0))


def phase(arg) -> dict:
    from precisionwear.coupling import phase_moderation
    scenario, seed = arg
    rng = np.random.default_rng(seed)
    n, k = 8, 20
    trt = np.arange(k) >= 10
    slopes = (0.2, 0.6) if scenario == "effect" else (0.4, 0.4)
    z = rng.normal(size=(n, k))
    x = rng.normal(size=(n, 1)) + z + trt
    y = rng.normal(0, np.sqrt(0.5), (n, 1)) + np.where(trt, slopes[1], slopes[0]) * z + trt + rng.normal(size=(n, k))
    pm = phase_moderation(study(x, y, phases=["baseline"] * 10 + ["treatment"] * 10), "ema:x", "fnirs:y",
                          phases=("baseline", "treatment"))
    est, se = pm.interaction["estimate"], pm.interaction["se"]
    planted = slopes[1] - slopes[0]
    return dict(scenario=scenario, seed=seed, estimate=est, se=se, p=pm.interaction["p"], p_fisher=pm.p_fisher,
                planted=planted, covered=abs(est - planted) <= 1.96 * se)


def run(ctx: C.Context) -> dict:
    F = pd.DataFrame(ctx.map(fallacy, [9000 + i for i in range(ctx.n(300, 10))], chunksize=8))
    ctx.table(F, "e05_fallacy")
    P = pd.DataFrame(ctx.map(fpr, [(tau, 10_000 + 1000 * j + i) for j, tau in enumerate((0.0, 0.3))
                                   for i in range(ctx.n(400, 10))], chunksize=8))
    ctx.table(P, "e05_fpr")
    LG = pd.concat(ctx.map(lagged, [11_000 + i for i in range(ctx.n(300, 10))], chunksize=8), ignore_index=True)
    ctx.table(LG, "e05_lagged")
    PH = pd.DataFrame(ctx.map(phase, [(s, 12_000 + 1000 * j + i) for j, s in enumerate(("effect", "null"))
                                      for i in range(ctx.n(300, 10))], chunksize=8))
    ctx.table(PH, "e05_phase")
    plot(ctx, F, P, LG, PH)

    peak = LG.loc[LG.groupby("seed")["r"].apply(lambda r: r.abs().idxmax())]
    rates = {}
    for tau, g in P.groupby("tau"):
        rates[f"tau={tau}"] = {m: C.r4((g[f"p_{m}"] < 0.05).mean()) for m in ("random_slope", "intercept_only", "pooled")}
    eff, nul = PH[PH.scenario == "effect"], PH[PH.scenario == "null"]
    return {"planted": {"within": BW, "between": BB, "pooled": C.r4(POOLED)},
            "pooled_mean": C.r4(F["pooled"].mean()), "within_mean": C.r4(F["within"].mean()),
            "between_mean": C.r4(F["between"].mean()),
            "within_ci_coverage": C.r4(F["cover_within"].mean()), "between_ci_coverage": C.r4(F["cover_between"].mean()),
            "between_expected_manifest": C.r4(MANIFEST),
            "between_ci_coverage_of_manifest": C.r4(F["cover_between_manifest"].mean()),
            "share_pooled_wrong_sign": C.r4((np.sign(F["pooled"]) != np.sign(BW)).mean()),
            "share_within_correct_sign": C.r4((np.sign(F["within"]) == np.sign(BW)).mean()),
            "within_fpr": rates,
            "lag_peak_correct": C.r4((peak["lag"] == 2).mean()),
            "lag2_r_mean": C.r4(LG[LG.lag == 2]["r"].mean()), "lag2_r_planted": C.r4(0.5 / np.sqrt(1.25)),
            "phase_interaction_mean": C.r4(eff["estimate"].mean()), "phase_interaction_planted": 0.4,
            "phase_interaction_coverage": C.r4(eff["covered"].mean()),
            "phase_power": C.r4((eff["p"] < 0.05).mean()), "phase_fpr": C.r4((nul["p"] < 0.05).mean()),
            "phase_fisher_fpr": C.r4((nul["p_fisher"] < 0.05).mean())}


def plot(ctx, F, P, LG, PH) -> None:
    fig, axes = style.figure(2, 3, height=4.6)
    ax = axes[0]
    rng = np.random.default_rng(3)
    x, y = coupled(rng, 6, 12, BW, BB, VAR_MU)
    for i in range(6):
        ax.scatter(x[i], y[i], s=5, color=style.SERIES[i], alpha=0.7, lw=0)
        b = np.polyfit(x[i], y[i], 1)
        xx = np.array([x[i].min(), x[i].max()])
        ax.plot(xx, np.polyval(b, xx), color=style.SERIES[i], lw=1)
    b = np.polyfit(x.ravel(), y.ravel(), 1)
    xx = np.array([x.min(), x.max()])
    ax.plot(xx, np.polyval(b, xx), color=style.INK, lw=1.6, ls="--", label=f"pooled slope {b[0]:+.2f}")
    ax.plot([], [], color=style.INK_SECONDARY, lw=1, label=f"within, planted {BW:+.1f}")
    ax.set_xlabel("x (e.g. stress)")
    ax.set_ylabel("y (e.g. activation)")
    ax.set_title("Six people")
    ax.legend(loc="upper left", fontsize=5.5)

    ax = axes[1]
    cols = [("pooled", "pooled OLS", POOLED), ("within", "within", BW), ("between", "between", BB)]
    data = [F[c].dropna() for c, _, _ in cols]
    parts = ax.violinplot(data, positions=range(3), showextrema=False, widths=0.7)
    for pc, c in zip(parts["bodies"], (style.SERIES[1], style.SERIES[0], style.SERIES[2])):
        pc.set_facecolor(c)
        pc.set_alpha(0.55)
        pc.set_edgecolor("none")
    for j, (_, _, truth) in enumerate(cols):
        ax.plot([j - 0.35, j + 0.35], [truth, truth], color=style.TRUTH, lw=1.2, label="planted" if j == 0 else None)
    ax.plot([1.65, 2.35], [MANIFEST, MANIFEST], color=style.TRUTH, lw=0.9, ls=":", label="manifest-mean expectation")
    ax.axhline(0, color=style.INK_MUTED, lw=0.6)
    ax.set_xticks(range(3), ["pooled\nOLS", "within", "between"])
    ax.set_ylabel("slope estimate")
    ax.set_title(f"Estimates, {len(F)} studies")
    ax.legend(loc="lower left", fontsize=5.5)

    ax = axes[2]
    names = [("random_slope", "random slope"), ("intercept_only", "intercept only"), ("pooled", "pooled OLS")]
    for j, (tau, g) in enumerate(P.groupby("tau")):
        for m, (col, _) in enumerate(names):
            r = C.rate(g[f"p_{col}"] < 0.05)
            ax.bar(m + (j - 0.5) * 0.38, r["rate"], width=0.36, color=style.SERIES[j],
                   label=f"slope SD τ = {tau}" if m == 0 else None)
            ax.errorbar(m + (j - 0.5) * 0.38, r["rate"], yerr=C.yerr([r["rate"]], [r["lo"]], [r["hi"]]),
                        color=style.INK, lw=0.8)
    style.nominal(ax, 0.05)
    ax.set_yscale("symlog", linthresh=0.05)
    ax.set_yticks([0, 0.05, 0.2, 0.5, 1], ["0", ".05", ".2", ".5", "1"])
    ax.set_ylim(0, 1.1)
    ax.minorticks_off()
    ax.set_xticks(range(3), ["random\nslope", "intercept\nonly", "pooled\nOLS"])
    ax.set_ylabel("P(p < .05), within effect = 0")
    ax.set_title("Within-effect false positives")
    ax.legend(loc="upper left", fontsize=5.5)

    ax = axes[3]
    g = LG.groupby("lag")["r"]
    lags = g.mean().index.to_numpy()
    ax.errorbar(lags, g.mean(), yerr=C.yerr(g.mean(), g.quantile(0.05), g.quantile(0.95)), color=style.SERIES[0],
                marker="o", ms=3.5, lw=0, elinewidth=1, label="estimate (mean, 5-95%)")
    ax.scatter(lags, LG.groupby("lag")["planted"].first(), marker="_", s=120, color=style.TRUTH, zorder=3,
               label="planted")
    ax.axhline(0, color=style.INK_MUTED, lw=0.6)
    ax.set_xlabel("lag k (x at t, y at t + k)")
    ax.set_ylabel("within-person r")
    ax.set_title("Lagged coupling, L = 2")
    ax.legend(loc="upper left", fontsize=5.5)

    ax = axes[4]
    for j, (sc, g) in enumerate(PH.groupby("scenario", sort=False)):
        ax.hist(g["estimate"], bins=25, color=style.SERIES[j], alpha=0.6, label=f"planted {g['planted'].iloc[0]:.1f}")
        ax.axvline(g["planted"].iloc[0], color=style.TRUTH, ls="--", lw=0.8)
    ax.set_xlabel("slope change, treatment - baseline")
    ax.set_ylabel("studies")
    ax.set_title("Phase moderation: estimates")
    ax.legend(loc="upper left", fontsize=5.5)

    ax = axes[5]
    nul = PH[PH.scenario == "null"]
    u = np.linspace(0, 1, 101)
    for j, (col, name) in enumerate((("p", "interaction (mixed model)"), ("p_fisher", "Fisher z of phase r"))):
        ax.plot(u, [(nul[col] <= v).mean() for v in u], color=style.SERIES[j], label=name)
    style.identity(ax, 0, 1)
    ax.set_xlabel("nominal level")
    ax.set_ylabel("P(p ≤ level), no moderation")
    ax.set_title("Phase moderation: null")
    ax.legend(loc="lower right", fontsize=5.5)
    style.label_panels(axes)
    ctx.figure(fig, NAME)


if __name__ == "__main__":
    C.main(__import__(__name__))
