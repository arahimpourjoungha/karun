"""E15. Interrupted time series under autocorrelation, clinical effect-size translation, and missing data.

Design
------
(a-b) Per-person segmented regression
(:func:`~precisionwear.intervention.segmented_regression`). Series of
``n`` = 16 or 32 sessions, switch at the midpoint, AR(1) errors with unit
marginal variance and ``rho`` in {0, 0.3, 0.6}. Null scenario: no level or
slope change (false-positive rate of each, two-sided alpha = .05). Effect
scenario: level change 1.0 and slope change 0.1 per session (bias and 95%
CI coverage). Standard errors: naive OLS, Newey-West HAC and AR(1) GLS
integrated over rho (weights from its restricted likelihood). Each replicate
fits all three to the same series.

(c) Multilevel ITS (:func:`~precisionwear.intervention.multilevel_its`):
8 people x 20 sessions, staggered switches (sessions 7-13), per-person
level change 0.5 (SD 0.2 between people), no slope change, AR(1) errors
with rho = 0.5. Residuals modelled as independent ("iid") or AR(1) through
:func:`~precisionwear.longitudinal.fit_named`; FPR of the slope change and
coverage of the level change.

(d) Effect-size translation (:mod:`precisionwear.intervention.clinical`).
For d in 0..2, 20 000 draws per group: Mann-Whitney AUC of normal data
against ``Phi(d / sqrt 2)`` (Kraemer & Kupfer 2006), and of log-normal
data with the same d (where the formula need not hold). Coverage of the
percentile-bootstrap Mann-Whitney AUC interval
(:func:`~precisionwear.intervention.effect_translation`) for the true AUC
at 10 vs 10 and 20 vs 20 observations.

(e) MNAR diagnostic (:func:`~precisionwear.missing.missingness_diagnostics`).
Simulator null preset, 12 people x 12 sessions, EMA compliance 0.75, the
``stressed`` item; ``EMAConfig.mnar`` in {0, -0.5, -1.0} (log-odds of
answering per within-person SD of the day's stress). Rejection rate of the
joint MCAR test and of the previous-value term: the FPR at mnar = 0, the
power otherwise.

(f) Tipping point (:func:`~precisionwear.missing.delta_adjusted_mi`).
The same study with mnar = -1.0, simulated twice with the same seed: once
with missing prompts, once with every prompt answered (the latent states
and item responses are identical, so the second is the complete data).
Per person, the analysis of interest is the person's mean "stressed"
rating (mean of daily means, SE from the daily means); the truth is that
analysis on the complete data. Imputation under MAR from the person's own
observed values (phase as covariate), m = 20, deltas 0..2.5 scale points
plus the oracle delta (mean of the true missing values minus mean of the
MAR imputations). Reported: bias at delta = 0 and at the oracle delta,
95% CI coverage of the truth at both, and whether the delta curve brackets
the truth. Coverage is against the complete-data estimate, which shares
the sampling variation of the observed part, so it is conservative.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

import _common as C
from _common import style

NAME = "e15_its_missing"
TITLE = "Interrupted time series, effect-size translation and missing data"
OUTPUTS = {
    "e15_its_missing.pdf/.png": "Figure E15: ITS false positives and coverage by SE method and autocorrelation, "
                                "multilevel ITS with iid vs AR(1) residuals, AUC translation, MNAR diagnostic power, "
                                "delta-adjusted MI against the truth.",
    "e15_its.csv": "Per replicate x scenario x SE method: n, rho, planted level/slope change, estimates, SEs, df, p, "
                   "CI coverage flags.",
    "e15_its_summary.csv": "Per n x rho x scenario x SE method x term: rejection rate (Wilson CI), bias, coverage.",
    "e15_its_multilevel.csv": "Per replicate x residual model x term: estimate, se, df, p, coverage flag.",
    "e15_effect_translation.csv": "Per d x distribution: Mann-Whitney AUC, Phi(d/sqrt2), SRD, NNT; and bootstrap "
                                  "AUC interval coverage by sample size.",
    "e15_mnar_diagnostic.csv": "Per replicate x mnar strength: joint F test p, previous-value log-odds and p.",
    "e15_tipping.csv": "Per replicate x person: truth, estimate/CI at delta 0 and at the oracle delta, oracle delta, "
                       "tipping points, bracketing flag.",
}

SE_METHODS = ("ols", "hac", "ar1")
RHOS = (0.0, 0.3, 0.6)
NS = (16, 32)
EFFECT = dict(level=1.0, slope=0.1)


def ar_noise(n: int, rho: float, rng: np.random.Generator) -> np.ndarray:
    e = np.empty(n)
    e[0] = rng.standard_normal()
    for k in range(1, n):
        e[k] = rho * e[k - 1] + np.sqrt(1 - rho**2) * rng.standard_normal()
    return e


def its_rep(arg) -> list[dict]:
    from precisionwear.intervention import segmented_regression
    n, rho, scenario, seed = arg
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    d = t >= n // 2
    lvl, slp = (EFFECT["level"], EFFECT["slope"]) if scenario == "effect" else (0.0, 0.0)
    y = 0.05 * t + lvl * d + slp * (t - n // 2) * d + ar_noise(n, rho, rng)
    rows = []
    for se in SE_METHODS:
        r = segmented_regression(y, t, d, se=se)
        row = dict(n=n, rho=rho, scenario=scenario, seed=seed, se_method=se, rho_hat=r["rho"], df=r["df"])
        for term, truth in (("level_change", lvl), ("slope_change", slp)):
            row |= {f"{term}_truth": truth, term: r[term], f"{term}_se": r[f"{term}_se"],
                    f"{term}_p": r[f"{term}_p"],
                    f"{term}_covered": bool(r[f"{term}_low"] <= truth <= r[f"{term}_high"])}
        rows.append(row)
    return rows


def its_summary(T: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (n, rho, sc, se), g in T.groupby(["n", "rho", "scenario", "se_method"], sort=True):
        for term in ("level_change", "slope_change"):
            rej = C.rate(g[f"{term}_p"] < 0.05)
            cov = C.rate(g[f"{term}_covered"])
            rows.append(dict(n=n, rho=rho, scenario=sc, se_method=se, term=term, reject=rej["rate"],
                             reject_lo=rej["lo"], reject_hi=rej["hi"], coverage=cov["rate"], coverage_lo=cov["lo"],
                             coverage_hi=cov["hi"], bias=(g[term] - g[f"{term}_truth"]).mean(),
                             mean_se=g[f"{term}_se"].mean(), sd_estimate=g[term].std(), reps=len(g)))
    return pd.DataFrame(rows)


def its_study(seed: int, n_subjects: int = 8, n_sessions: int = 20, rho: float = 0.5):
    from precisionwear import Study
    rng = np.random.default_rng(seed)
    switches = np.round(np.linspace(6, 12, n_subjects)).astype(int)
    sess, feats = [], []
    for i, sw in enumerate(switches):
        sb = f"p{i + 1:02d}"
        k = np.arange(n_sessions, dtype=float)
        trt = k >= sw
        y = (rng.normal(0, 1) + rng.normal(0.03, 0.02) * k + rng.normal(0.5, 0.2) * trt
             + ar_noise(n_sessions, rho, rng))
        ids = [str(j + 1) for j in range(n_sessions)]
        sess.append(pd.DataFrame(dict(subject=sb, session=ids, start=pd.Timestamp("2026-01-05")
                                      + pd.to_timedelta(2 * k, unit="D"), task="t",
                                      phase=np.where(trt, "treatment", "baseline"), order=k + 1)))
        feats.append(pd.DataFrame(dict(subject=sb, session=ids, task="t", modality="ema", measure="y", value=y)))
    return Study(sessions=pd.concat(sess, ignore_index=True), features=pd.concat(feats, ignore_index=True))


def multilevel_rep(seed: int) -> list[dict]:
    from precisionwear.intervention import multilevel_its
    st = its_study(seed)
    rows = []
    for res in ("iid", "ar1"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = multilevel_its(st, residual=res)
        for r in out.itertuples():
            truth = 0.5 if r.term == "level_change" else (0.03 if r.term == "baseline_slope" else 0.0)
            rows.append(dict(seed=seed, residual=res, term=r.term, estimate=r.estimate, se=r.se, df=r.df, p=r.p,
                             truth=truth, covered=bool(r.low <= truth <= r.high)))
    return rows


def translation(arg) -> tuple[pd.DataFrame, pd.DataFrame]:
    from precisionwear.intervention import auc_mann_whitney, d_to_auc, d_to_nnt, effect_translation
    seed, reps = arg
    rng = np.random.default_rng(seed)
    rows = []
    for d in (0.0, 0.2, 0.5, 0.8, 1.2, 1.6, 2.0):
        for dist in ("normal", "lognormal"):
            if dist == "normal":
                c, t = rng.standard_normal(20_000), rng.standard_normal(20_000) + d
            else:                           # same skewed shape, means d pooled SDs apart
                c, t = np.exp(rng.standard_normal(20_000)), np.exp(rng.standard_normal(20_000))
                t = t + d * np.sqrt(np.exp(1) * (np.exp(1) - 1))
            auc = auc_mann_whitney(t[:4000], c[:4000])
            rows.append(dict(d=d, distribution=dist, auc_mw=auc, auc_formula=float(d_to_auc(d)),
                             srd_mw=2 * auc - 1, nnt_formula=float(d_to_nnt(d))))
    cov = []
    for n in (10, 20):
        for d in (0.0, 0.8):
            true_auc = float(d_to_auc(d))
            hits = []
            for _ in range(reps):
                r = effect_translation(rng.standard_normal(n) + d, rng.standard_normal(n), n_boot=500, rng=rng)
                hits.append(r["auc_mw_low"] <= true_auc <= r["auc_mw_high"])
            cov.append(dict(n_per_group=n, d=d, true_auc=true_auc, seed=seed, covered=float(np.mean(hits)),
                            reps=reps))
    return pd.DataFrame(rows), pd.DataFrame(cov)


def ema_sim(mnar: float, seed: int, compliance: float = 0.75):
    from precisionwear.simulate import null_config, simulate_study
    cfg = null_config(n_subjects=12, n_sessions=12, minute_coverage="none", tasks=("NBack",), seed=seed)
    cfg.brain.fnirs = cfg.brain.eeg = False
    cfg.ema.mnar, cfg.ema.compliance, cfg.ema.item_skip = mnar, compliance, 0.0
    return simulate_study(cfg)


def ema_occasions(sim):
    from precisionwear.missing import attach_phase, prompt_occasions
    return attach_phase(prompt_occasions(sim.truth.ema_prompts, ["stressed"]), sim.study)


def diagnostic_rep(arg) -> dict:
    from precisionwear.missing import missingness_diagnostics
    mnar, seed = arg
    D = missingness_diagnostics(ema_occasions(ema_sim(mnar, seed)))
    pv = D.pooled.set_index("term").loc["previous_value"]
    return dict(mnar=mnar, seed=seed, p_joint=float(D.joint["p"].iloc[0]), prev_log_odds=pv["log_odds"],
                prev_p=pv["p"], missing_rate=float(D.compliance["missing"].sum() / D.compliance["scheduled"].sum()))


def person_mean(df: pd.DataFrame) -> tuple[float, float, int]:
    """Mean of daily means and its SE from the days (prompts within a day share the day's state)."""
    daily = df.groupby("day")["value"].mean()
    return float(daily.mean()), float(daily.std(ddof=1) / np.sqrt(daily.size)), daily.size - 1


DELTAS = tuple(np.round(np.arange(0, 2.51, 0.25), 2))


def tipping_rep(arg) -> tuple[list[dict], dict | None]:
    from precisionwear.missing import delta_adjusted_mi, impute_mar
    seed, max_persons = arg
    obs = ema_occasions(ema_sim(-1.0, seed))
    obs["day"] = pd.to_datetime(obs["time"]).dt.normalize()
    full = ema_occasions(ema_sim(0.0, seed, compliance=1 - 1e-9))
    key = ["subject", "time"]
    full = obs[key + ["day"]].merge(full[key + ["value"]], on=key, how="left")
    rows, example = [], None
    for sb in sorted(obs["subject"].unique())[:max_persons]:
        q = obs[obs["subject"] == sb].reset_index(drop=True)
        f = full[full["subject"] == sb].reset_index(drop=True)
        miss = q["value"].isna().to_numpy()
        if miss.sum() < 5:
            continue
        truth = person_mean(f)[0]
        mi_seed = seed * 100 + int(miss.sum())
        imps, _, _ = impute_mar(q, fixed=["treated"], m=20, rng=mi_seed)
        oracle = float(f["value"].to_numpy()[miss].mean() - imps.mean())
        R = delta_adjusted_mi(q, person_mean, deltas=DELTAS + (round(oracle, 6),), fixed=["treated"], m=20,
                              null=truth, rng=mi_seed)
        T = R.table.set_index("delta")
        r0, ro = T.loc[0.0], T.loc[round(oracle, 6)]
        hi_end = T.loc[max(DELTAS), "estimate"]
        rows.append(dict(seed=seed, subject=sb, n_missing=int(miss.sum()), truth=truth, oracle_delta=oracle,
                         sigma=R.sigma, est_mar=r0["estimate"], low_mar=r0["low"], high_mar=r0["high"],
                         est_oracle=ro["estimate"], low_oracle=ro["low"], high_oracle=ro["high"],
                         covered_mar=bool(r0["low"] <= truth <= r0["high"]),
                         covered_oracle=bool(ro["low"] <= truth <= ro["high"]),
                         bracketed=bool(min(r0["estimate"], hi_end) <= truth <= max(r0["estimate"], hi_end)),
                         tip_below=R.tipping_point["below"], tip_above=R.tipping_point["above"],
                         fmi_mar=r0["fmi"]))
        if example is None:
            example = dict(table=R.table[R.table["delta"].isin(DELTAS)], truth=truth, oracle=oracle, null=truth)
    return rows, example


def run(ctx: C.Context) -> dict:
    reps = ctx.n(2000, 20)
    jobs = [(n, rho, sc, 150_000 + 100_000 * j + i) for j, (n, rho, sc) in
            enumerate((n, rho, sc) for n in NS for rho in RHOS for sc in ("null", "effect")) for i in range(reps)]
    T = pd.DataFrame([r for rows in ctx.map(its_rep, jobs, chunksize=200) for r in rows])
    ctx.table(T, "e15_its")
    S = its_summary(T)
    ctx.table(S, "e15_its_summary")

    ML = pd.DataFrame([r for rows in ctx.map(multilevel_rep, [160_000 + i for i in range(ctx.n(200, 2))])
                       for r in rows])
    ctx.table(ML, "e15_its_multilevel")

    tr = ctx.map(translation, [(170_000 + i, ctx.n(200, 10)) for i in range(ctx.n(5, 1))])
    TR = tr[0][0]
    COV = pd.concat([c for _, c in tr], ignore_index=True).groupby(["n_per_group", "d", "true_auc"],
                                                                   as_index=False).agg(covered=("covered", "mean"),
                                                                                       reps=("reps", "sum"))
    ctx.table(pd.concat([TR.assign(kind="translation"), COV.assign(kind="bootstrap_coverage")],
                        ignore_index=True), "e15_effect_translation")

    nd = ctx.n(100, 1)
    DG = pd.DataFrame(ctx.map(diagnostic_rep, [(m, 180_000 + 1000 * j + i) for j, m in
                                               enumerate((0.0, -0.5, -1.0)) for i in range(nd)]))
    ctx.table(DG, "e15_mnar_diagnostic")

    tp = ctx.map(tipping_rep, [(190_000 + i, ctx.n(12, 4)) for i in range(ctx.n(40, 1))])
    TP = pd.DataFrame([r for rows, _ in tp for r in rows])
    ctx.table(TP, "e15_tipping")
    example = next(e for _, e in tp if e is not None)

    plot(ctx, S, ML, TR, DG, example)

    def its_get(n, rho, sc, se, term, col):
        q = S[(S.n == n) & (S.rho == rho) & (S.scenario == sc) & (S.se_method == se) & (S.term == term)]
        return C.r4(q[col].iloc[0])

    its = {f"n{n}/rho{rho}": {se: {"fpr_level": its_get(n, rho, "null", se, "level_change", "reject"),
                                   "fpr_slope": its_get(n, rho, "null", se, "slope_change", "reject"),
                                   "coverage_level": its_get(n, rho, "effect", se, "level_change", "coverage"),
                                   "coverage_slope": its_get(n, rho, "effect", se, "slope_change", "coverage")}
                              for se in SE_METHODS} for n in NS for rho in RHOS}
    bias = {f"n{n}/rho{rho}": {"level": its_get(n, rho, "effect", "ar1", "level_change", "bias"),
                               "slope": its_get(n, rho, "effect", "ar1", "slope_change", "bias")}
            for n in NS for rho in RHOS}
    ml = {}
    for res, g in ML.groupby("residual"):
        s, lv = g[g.term == "slope_change"], g[g.term == "level_change"]
        ml[res] = {"fpr_slope_change": C.r4((s["p"] < 0.05).mean()), "coverage_level": C.r4(lv["covered"].mean()),
                   "mean_level": C.r4(lv["estimate"].mean()), "planted_level": 0.5}
    dg = {str(m): {"reject_joint": C.r4((g["p_joint"] < 0.05).mean()),
                   "reject_previous_value": C.r4((g["prev_p"] < 0.05).mean()),
                   "mean_previous_value_log_odds": C.r4(g["prev_log_odds"].mean()),
                   "missing_rate": C.r4(g["missing_rate"].mean())} for m, g in DG.groupby("mnar")}
    normal = TR[TR.distribution == "normal"]
    return {"its_per_person": its, "its_bias_ar1_effect": bias, "planted_effect": EFFECT,
            "its_multilevel_rho0.5": ml,
            "auc_translation_max_abs_error_normal": C.r4((normal["auc_mw"] - normal["auc_formula"]).abs().max()),
            "auc_translation_max_abs_error_lognormal": C.r4(
                (TR[TR.distribution == "lognormal"]["auc_mw"] - TR[TR.distribution == "lognormal"]["auc_formula"])
                .abs().max()),
            "auc_bootstrap_coverage": {f"n{int(r.n_per_group)}/d{r.d}": C.r4(r.covered) for r in COV.itertuples()},
            "mnar_diagnostic": dg,
            "tipping": {"persons": len(TP), "bias_mar": C.r4((TP["est_mar"] - TP["truth"]).mean()),
                        "bias_oracle_delta": C.r4((TP["est_oracle"] - TP["truth"]).mean()),
                        "coverage_mar": C.r4(TP["covered_mar"].mean()),
                        "coverage_oracle_delta": C.r4(TP["covered_oracle"].mean()),
                        "bracketed_by_delta_grid": C.r4(TP["bracketed"].mean()),
                        "mean_oracle_delta": C.r4(TP["oracle_delta"].mean()),
                        "mean_imputation_sigma": C.r4(TP["sigma"].mean())}}


def plot(ctx, S, ML, TR, DG, example) -> None:
    fig, axes = style.figure(2, 3, height=4.6)
    colors = dict(zip(SE_METHODS, style.SERIES))
    labels = {"ols": "naive OLS", "hac": "Newey-West", "ar1": "AR(1) GLS"}
    ax = axes[0]
    q = S[(S.scenario == "null") & (S.term == "slope_change") & (S.n == 16)]
    for se in SE_METHODS:
        g = q[q.se_method == se]
        ax.errorbar(g["rho"], g["reject"], C.yerr(g["reject"], g["reject_lo"], g["reject_hi"]), marker="o",
                    color=colors[se], label=labels[se])
    style.nominal(ax, 0.05)
    ax.set(xlabel="AR(1) rho", ylabel="false-positive rate", title="Slope change, null, n = 16")
    ax.legend()
    ax = axes[1]
    q = S[(S.scenario == "effect") & (S.n == 16)]
    for se in SE_METHODS:
        for term, ls in (("level_change", "-"), ("slope_change", "--")):
            g = q[(q.se_method == se) & (q.term == term)]
            ax.plot(g["rho"], g["coverage"], marker="o", ls=ls, color=colors[se])
    style.nominal(ax, 0.95)
    ax.set(xlabel="AR(1) rho", ylabel="95% CI coverage", title="Coverage (solid level, dashed slope)")
    ax = axes[2]
    xs = np.arange(2)
    for k, res in enumerate(("iid", "ar1")):
        g = ML[ML.residual == res]
        fpr = (g.loc[g.term == "slope_change", "p"] < 0.05).mean()
        cov = g.loc[g.term == "level_change", "covered"].mean()
        ax.bar(xs + (k - 0.5) * 0.35, [fpr, cov], 0.35, color=style.SERIES[k], label=f"{res} residual")
    style.nominal(ax, 0.05)
    style.nominal(ax, 0.95)
    ax.set_xticks(xs, ["FPR slope change", "coverage level"])
    ax.set(ylim=(0, 1), title="Multilevel ITS, rho = 0.5")
    ax.legend()
    ax = axes[3]
    from precisionwear.intervention import d_to_auc
    dd = np.linspace(0, 2, 100)
    ax.plot(dd, d_to_auc(dd), color=style.TRUTH, ls="--", lw=0.8, label="Phi(d / sqrt 2)")
    for k, dist in enumerate(("normal", "lognormal")):
        g = TR[TR.distribution == dist]
        ax.plot(g["d"], g["auc_mw"], "o", color=style.SERIES[k], label=f"{dist} (Mann-Whitney)")
    ax.set(xlabel="Cohen's d", ylabel="AUC", title="d to AUC")
    ax.legend()
    ax = axes[4]
    for k, col in enumerate(("p_joint", "prev_p")):
        r = DG.groupby("mnar")[col].apply(lambda p: (p < 0.05).mean())
        ax.plot(-r.index, r.values, marker="o", color=style.SERIES[k],
                label="joint MCAR test" if col == "p_joint" else "previous value")
    style.nominal(ax, 0.05)
    ax.set(xlabel="planted MNAR (-mnar, log-odds per SD)", ylabel="rejection rate", ylim=(0, 1.02),
           title="MNAR diagnostic")
    ax.legend()
    ax = axes[5]
    T = example["table"]
    style.band(ax, T["delta"], T["low"], T["high"], style.SERIES[0])
    ax.plot(T["delta"], T["estimate"], color=style.SERIES[0], label="pooled MI estimate")
    ax.axhline(example["truth"], color=style.TRUTH, ls="--", lw=0.8, label="complete-data truth")
    ax.axvline(example["oracle"], color=style.SERIES[1], ls=":", lw=0.9, label="oracle delta")
    ax.set(xlabel="delta (scale points)", ylabel="person mean 'stressed'", title="Delta-adjusted MI, one person")
    ax.legend()
    style.label_panels(axes)
    ctx.figure(fig, NAME)


if __name__ == "__main__":
    C.main(__import__(__name__))
