"""E14. Location-scale models: recovering treatment and trait effects on how much people fluctuate.

Design
------
Each simulated study has G people (3, 8, 20, 50) with S daily sessions each
(15, 30, 60) of one EMA feature, an AB design with each person's switch to
treatment uniform over the middle third of their sessions (staggered), and a
person-level trait x_i ~ N(0, 1). The generating model is the MELS::

    y_ij = b_T T_ij + v_i + e_ij,     log var(e_ij) = a_T T_ij + a_x x_i + omega_i
    (omega_i, v_i) ~ N(0, [[0.5^2, 0.4*0.5*1], [., 1^2]])

Scenarios: ``planted`` (b_T = 0.3, a_T = -0.5, i.e. treatment shrinks the
residual SD to exp(-0.25) = 0.78 of baseline, a_x = 0.3 per trait SD);
``null`` (b_T = a_T = a_x = 0); ``heterogeneous`` (a_T,i ~ N(0, 0.4^2) per
person, zero on average; G = 8, 20, 50, S = 30) and ``no_scale_re``
(sd(omega) = 0; G = 8, 20, S = 30, for the random-scale LR test).

Every study is analysed with
:func:`~precisionwear.longitudinal.location_scale` (mean: treated; scale:
treated + trait). With 3 people the gate refuses the random scale; the MELS
is then forced (``override=True``) to show why, and the default per-person
fallback is recorded too. Reported against the planted values: a_T, a_x,
b_T (bias, 95% CI coverage on the module's between-within df, false-positive
rate under the null, with a_x also tested on a normal reference to show what
the G - 2 df buys), sd(omega) and corr(v, omega) (median and 5-95% range,
CI coverage), the per-person REML heteroscedastic test of a_T (single-person
false-positive rate and coverage), the two-stage summary-statistics test,
and the LR test of sd(omega) = 0 (chi-bar-square). A standard linear mixed
model with iid residuals (:func:`~precisionwear.longitudinal.fit_named`) is
fitted to the same data: it has one residual variance, so the SD ratio it
implies between phases is 1 whatever was planted, and its CI for b_T is
recorded. Finally each person's iSD from
:func:`~precisionwear.longitudinal.iv_metrics` is correlated with the
empirical-Bayes omega_i, and both with the planted omega_i.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats

import _common as C
from _common import style

NAME = "e14_location_scale"
TITLE = "Location-scale models (treatment and trait effects on within-person variability)"
OUTPUTS = {
    "e14_location_scale.pdf/.png": "Figure E14: scale-effect recovery, CI coverage, false-positive rates, sd(omega) "
                                   "and corr(v, omega) recovery, SD ratio from MELS vs the iid LMM, heterogeneous "
                                   "scale effects (MELS vs two-stage), iSD vs empirical-Bayes scale.",
    "e14_fits.csv": "Per replicate: scenario, people, sessions, fit (mels / forced / per_person), estimates, SEs, df "
                    "and p of a_T, a_x, b_T; sd(omega), corr(v, omega) with CIs; LMM b_T; two-stage a_T; LR test "
                    "of sd(omega) = 0; correlations of log iSD and EB omega with the planted omega.",
    "e14_person_fits.csv": "Per replicate: per-person REML heteroscedastic a_T test, rejection rate and coverage "
                           "over that study's people.",
    "e14_summary.csv": "Per scenario x people x sessions x fit: bias, coverage and rejection rates with Wilson "
                       "intervals, sd(omega) and corr medians with 5-95% ranges.",
}

PEOPLE = (3, 8, 20, 50)
SESSIONS = (15, 30, 60)
B_T, A_T, A_X = 0.3, -0.5, 0.3
SD_V, SD_OM, RHO = 1.0, 0.5, 0.4
HET_SD = 0.4
FEATURE = "ema:mood"


def simulate(G: int, S: int, seed: int, scenario: str):
    """A Study with one feature from the planted MELS, and the planted person effects."""
    from helpers_longitudinal import sessions_table, subject_ids
    from precisionwear import Study
    rng = np.random.default_rng(seed)
    planted = scenario == "planted"
    s_om = 0.0 if scenario == "no_scale_re" else SD_OM
    C_ = np.array([[s_om ** 2, RHO * s_om * SD_V], [RHO * s_om * SD_V, SD_V ** 2]])
    re = rng.multivariate_normal([0.0, 0.0], C_, G)
    x = rng.normal(size=G)
    a_i = rng.normal(0, HET_SD, G) if scenario == "heterogeneous" else np.full(G, A_T if planted else 0.0)
    switch = rng.integers(S // 3, 2 * S // 3 + 1, G)
    T = (np.arange(S)[None, :] >= switch[:, None]).astype(float)
    lv = a_i[:, None] * T + (A_X if planted else 0.0) * x[:, None] + re[:, :1]
    Y = (B_T if planted else 0.0) * T + re[:, 1:] + rng.normal(size=(G, S)) * np.exp(lv / 2)
    ids = subject_ids(G)
    sess = sessions_table(G, S)
    sess["phase"] = np.where(T.ravel() > 0, "treatment", "baseline")
    feats = pd.DataFrame({"subject": np.repeat(ids, S), "session": np.tile([str(k + 1) for k in range(S)], G),
                          "task": "all", "modality": "ema", "measure": "mood", "value": Y.ravel()})
    study = Study(participants=pd.DataFrame({"subject": ids, "group": None, "trait": x}), sessions=sess,
                  features=feats)
    return study, pd.DataFrame({"subject": ids, "omega": re[:, 0], "v": re[:, 1], "a_T": a_i})


def _ci_hit(est, se, df, true) -> bool:
    h = stats.t.ppf(0.975, df) * se
    return bool(est - h <= true <= est + h)


def one(arg) -> tuple[list[dict], list[dict]]:
    from precisionwear.longitudinal import fit_named, iv_metrics, location_scale
    scenario, G, S, seed = arg
    study, truth = simulate(G, S, seed, scenario)
    planted = scenario == "planted"
    a_t, a_x, b_t = (A_T, A_X, B_T) if planted else (0.0, 0.0, 0.0)
    rows, prow = [], []
    calls = [("mels", dict(random_scale=True, override=G < 8))]
    if G < 8:
        calls.append(("per_person", {}))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        isd = iv_metrics(study, FEATURE).set_index("subject")["isd"]
        for fit, kw in calls:
            res = location_scale(study, FEATURE, mean=["treated"], scale=["treated", "trait"],
                                 test_random_scale=scenario in ("planted", "no_scale_re") and fit == "mels", **kw)
            r = dict(scenario=scenario, n_subjects=G, n_sessions=S, seed=seed, fit=fit, kind=res.kind)
            c = res.coefficients.set_index(["submodel", "term"])
            for key, (sub, term), true in (("a_T", ("scale", "treated"), a_t), ("a_x", ("scale", "trait"), a_x),
                                           ("b_T", ("mean", "treated"), b_t)):
                if (sub, term) in c.index:
                    e = c.loc[(sub, term)]
                    r |= {key: e["estimate"], f"{key}_se": e["se"], f"{key}_df": e["df"], f"{key}_p": e["p"],
                          f"{key}_covered": _ci_hit(e["estimate"], e["se"], e["df"], true)}
            if res.kind == "mels":
                r["a_x_p_normal"] = 2 * stats.norm.sf(abs(c.loc[("scale", "trait"), "t"]))
                rd = res.random.set_index("parameter")
                for key, par, true in (("sd_omega", "sd(omega)", 0.0 if scenario == "no_scale_re" else SD_OM),
                                       ("rho", "corr(omega,intercept)", RHO), ("sd_v", "sd(intercept)", SD_V)):
                    q = rd.loc[par]
                    r[key] = q["estimate"]
                    if scenario != "no_scale_re":          # a log-scale interval cannot contain a zero SD
                        r[f"{key}_covered"] = bool(q["lo"] <= true <= q["hi"])
                p_ = res.persons.merge(truth.rename(columns={"omega": "omega_true"}), on="subject")
                eb, tru = p_["omega"].to_numpy(), p_["omega_true"].to_numpy()
                lisd = np.log(isd.reindex(p_["subject"]).to_numpy(float))
                r |= {"corr_eb_true": _corr(eb, tru), "corr_isd_eb": _corr(lisd, eb), "corr_isd_true": _corr(lisd, tru)}
                if res.random_scale_test:
                    r["lr_sd_omega_p"] = res.random_scale_test["p"]
                lmm = fit_named(_table(study), "value", ["treated"], group="subject", method="ml").coef("treated")
                r |= {"lmm_b_T": lmm["estimate"], "lmm_b_T_se": lmm["se"], "lmm_b_T_p": lmm["p"],
                      "lmm_b_T_covered": _ci_hit(lmm["estimate"], lmm["se"], lmm["df"], b_t), "lmm_sd_ratio": 1.0}
            ts = res.two_stage.set_index(["submodel", "term"])
            if ("scale", "treated") in ts.index:
                r |= {"two_stage_a_T_p": ts.loc[("scale", "treated"), "p"]}
            rows.append(r)
            if fit == "mels" and scenario in ("planted", "null"):
                pp = res.per_person[(res.per_person["submodel"] == "scale") & (res.per_person["term"] == "treated")]
                hit = [_ci_hit(e, s, d, a_t) for e, s, d in zip(pp["estimate"], pp["se"], pp["df"])]
                prow.append(dict(scenario=scenario, n_subjects=G, n_sessions=S, seed=seed, n_people=len(pp),
                                 reject=float((pp["p"] < 0.05).mean()), covered=float(np.mean(hit))))
    return rows, prow


def _corr(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 2 else np.nan


def _table(study) -> pd.DataFrame:
    from precisionwear.longitudinal import long_table
    T = long_table(study, FEATURE)
    return T.assign(treated=(T["phase"] == "treatment").astype(float))


def tasks(ctx: C.Context) -> list[tuple]:
    reps = ctx.n(80, 1)
    people, sessions = (PEOPLE, SESSIONS) if not ctx.quick else ((3, 8, 20), (15, 30))
    out = [(sc, G, S, 140000 + 1000 * G + 10 * S + i + (0 if sc == "planted" else 500))
           for sc in ("planted", "null") for G in people for S in sessions for i in range(reps)]
    out += [("heterogeneous", G, 30, 150000 + 1000 * G + i) for G in (8, 20, 50)[: 2 if ctx.quick else 3]
            for i in range(reps)]
    out += [("no_scale_re", G, 30, 160000 + 1000 * G + i) for G in (8, 20) for i in range(reps)]
    return out


def run(ctx: C.Context) -> dict:
    out = ctx.map(one, tasks(ctx), chunksize=2)
    F = pd.DataFrame([r for rows, _ in out for r in rows])
    P = pd.DataFrame([r for _, prow in out for r in prow])
    ctx.table(F, "e14_fits")
    ctx.table(P, "e14_person_fits")
    S = summarise(F)
    ctx.table(S, "e14_summary")
    plot(ctx, F, S)
    return headline(F, P, S)


def _rate(x) -> dict:
    x = pd.Series(x).dropna().astype(bool)
    return C.rate(x.to_numpy()) if len(x) else {"rate": np.nan, "lo": np.nan, "hi": np.nan, "n": 0}


def summarise(F: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (sc, G, S_, fit), g in F.groupby(["scenario", "n_subjects", "n_sessions", "fit"]):
        r = dict(scenario=sc, n_subjects=G, n_sessions=S_, fit=fit, n_rep=len(g),
                 se_missing=float(g["a_T_se"].isna().mean()) if "a_T_se" in g else np.nan)
        for k in ("a_T", "a_x", "b_T"):
            if k in g and g[k].notna().any():
                true = {"a_T": A_T, "a_x": A_X, "b_T": B_T}[k] if sc == "planted" else 0.0
                r[f"{k}_mean"] = g[k].mean()
                r[f"{k}_q025"], r[f"{k}_q975"] = g[k].quantile(0.025), g[k].quantile(0.975)
                r[f"{k}_bias"] = g[k].mean() - true if sc != "heterogeneous" or k != "a_T" else g[k].mean()
                cv, rj = _rate(g[f"{k}_covered"]), _rate(g[f"{k}_p"] < 0.05)
                r |= {f"{k}_coverage": cv["rate"], f"{k}_coverage_lo": cv["lo"], f"{k}_coverage_hi": cv["hi"],
                      f"{k}_reject": rj["rate"], f"{k}_reject_lo": rj["lo"], f"{k}_reject_hi": rj["hi"]}
        if "a_x_p_normal" in g and g["a_x_p_normal"].notna().any():
            r["a_x_reject_normal"] = _rate(g["a_x_p_normal"].dropna() < 0.05)["rate"]
        for k in ("sd_omega", "rho", "sd_v"):
            if k in g and g[k].notna().any():
                r |= {f"{k}_median": g[k].median(), f"{k}_q05": g[k].quantile(0.05), f"{k}_q95": g[k].quantile(0.95)}
                if f"{k}_covered" in g and g[f"{k}_covered"].notna().any():
                    r[f"{k}_coverage"] = _rate(g[f"{k}_covered"])["rate"]
        for k in ("two_stage_a_T_p", "lr_sd_omega_p", "lmm_b_T_p"):
            if k in g and g[k].notna().any():
                q = _rate(g[k].dropna() < 0.05)
                r |= {f"{k[:-2]}_reject": q["rate"], f"{k[:-2]}_reject_lo": q["lo"], f"{k[:-2]}_reject_hi": q["hi"]}
        if "lmm_b_T_covered" in g and g["lmm_b_T_covered"].notna().any():
            r["lmm_b_T_coverage"] = _rate(g["lmm_b_T_covered"])["rate"]
            r["se_ratio_lmm_mels"] = (g["lmm_b_T_se"] / g["b_T_se"]).median()
        for k in ("corr_eb_true", "corr_isd_eb", "corr_isd_true"):
            if k in g and g[k].notna().any():
                r[k] = g[k].mean()
        rows.append(r)
    return pd.DataFrame(rows)


def headline(F: pd.DataFrame, P: pd.DataFrame, S: pd.DataFrame) -> dict:
    m = S[S.fit == "mels"].set_index(["scenario", "n_subjects", "n_sessions"])

    def by(scen: str, col: str, sessions: int = 30) -> dict:
        q = m.xs(scen, level="scenario")
        q = q[q.index.get_level_values("n_sessions") == sessions]
        return {int(G): C.r4(v) for (G, _), v in q[col].items()} if col in q else {}

    pp = (P.groupby(["scenario", "n_sessions"])
          .apply(lambda g: pd.Series({"reject": g["reject"].mean(), "coverage": g["covered"].mean()}),
                 include_groups=False))
    het = m.xs("heterogeneous", level="scenario") if "heterogeneous" in m.index.get_level_values(0) else None
    nre = m.xs("no_scale_re", level="scenario") if "no_scale_re" in m.index.get_level_values(0) else None
    return {
        "planted": {"b_T": B_T, "a_T": A_T, "a_x": A_X, "sd_v": SD_V, "sd_omega": SD_OM, "rho": RHO,
                    "het_sd_a_T": HET_SD},
        "a_T_mean_by_people_S30": by("planted", "a_T_mean"),
        "a_T_coverage_by_people_S30": by("planted", "a_T_coverage"),
        "a_x_coverage_by_people_S30": by("planted", "a_x_coverage"),
        "b_T_coverage_by_people_S30": by("planted", "b_T_coverage"),
        "a_T_power_by_people_S30": by("planted", "a_T_reject"),
        "null_fpr_a_T_by_people_S30": by("null", "a_T_reject"),
        "null_fpr_a_x_by_people_S30": by("null", "a_x_reject"),
        "null_fpr_a_x_normal_ref_by_people_S30": by("null", "a_x_reject_normal"),
        "null_fpr_b_T_by_people_S30": by("null", "b_T_reject"),
        "se_missing_max_any_cell": C.r4(m["se_missing"].max()),
        "null_fpr_a_T_max_any_cell_G>=8": C.r4(m.xs("null", level="scenario").query("n_subjects >= 8")["a_T_reject"].max()),
        "sd_omega_median_by_people_S30": by("planted", "sd_omega_median"),
        "sd_omega_coverage_by_people_S30": by("planted", "sd_omega_coverage"),
        "rho_median_by_people_S30": by("planted", "rho_median"),
        "rho_5_95_by_people_S30": {int(G): [C.r4(a), C.r4(b)] for (G, S_), a, b in
                                   zip(m.xs("planted", level="scenario").index,
                                       m.xs("planted", level="scenario")["rho_q05"],
                                       m.xs("planted", level="scenario")["rho_q95"]) if S_ == 30},
        "lmm_b_T_coverage_by_people_S30": by("planted", "lmm_b_T_coverage"),
        "lmm_se_over_mels_se_by_people_S30": by("planted", "se_ratio_lmm_mels"),
        "lmm_implied_sd_ratio": 1.0, "planted_sd_ratio": C.r4(np.exp(A_T / 2)),
        "mels_sd_ratio_by_people_S30": {k: C.r4(np.exp(v / 2)) for k, v in by("planted", "a_T_mean").items()},
        "single_person_reml_fpr_by_sessions": {int(s): C.r4(v) for (sc, s), v in pp["reject"].items() if sc == "null"},
        "single_person_reml_coverage_by_sessions": {int(s): C.r4(v) for (sc, s), v in pp["coverage"].items()
                                                    if sc == "planted"},
        "heterogeneous_fpr_mels_by_people": ({int(G): C.r4(v) for (G, _), v in het["a_T_reject"].items()}
                                             if het is not None else {}),
        "heterogeneous_fpr_two_stage_by_people": ({int(G): C.r4(v) for (G, _), v in
                                                   het["two_stage_a_T_reject"].items()} if het is not None else {}),
        "lr_sd_omega_fpr_by_people": ({int(G): C.r4(v) for (G, _), v in nre["lr_sd_omega_reject"].items()}
                                      if nre is not None else {}),
        "lr_sd_omega_power_by_people_S30": by("planted", "lr_sd_omega_reject"),
        "corr_isd_eb_by_people_S30": by("planted", "corr_isd_eb"),
        "corr_eb_true_by_people_S30": by("planted", "corr_eb_true"),
        "corr_isd_true_by_people_S30": by("planted", "corr_isd_true"),
    }


def plot(ctx: C.Context, F: pd.DataFrame, S: pd.DataFrame) -> None:
    fig, axes = style.figure(2, 4, height=4.6)
    m = S[S.fit == "mels"]
    pl, nu = m[m.scenario == "planted"], m[m.scenario == "null"]
    sessions = sorted(pl["n_sessions"].unique())
    people = sorted(pl["n_subjects"].unique())

    def xaxis(ax, shade=True):
        if shade and min(people) < 8:
            ax.axvspan(min(people) * 0.85, 6, color=style.REFUSED, alpha=0.45, lw=0, zorder=0)
        ax.set_xscale("log")
        ax.set_xticks(people, [str(p) for p in people])
        ax.minorticks_off()
        ax.set_xlabel("people")

    ax = axes[0]
    for j, s in enumerate(sessions):
        q = pl[pl.n_sessions == s].sort_values("n_subjects")
        ax.plot(q["n_subjects"], q["a_T_mean"], color=style.SERIES[j], marker="o", ms=3, label=f"{s} sessions")
        style.band(ax, q["n_subjects"], q["a_T_q025"], q["a_T_q975"], style.SERIES[j], alpha=0.12)
    style.nominal(ax, A_T, label="planted")
    xaxis(ax)
    ax.set_ylabel("treatment effect on log variance")
    ax.set_title("Scale effect a_T")
    ax.legend(fontsize=5.5, loc="upper right")

    ax = axes[1]
    for j, (k, lab) in enumerate((("a_T", "a_T (within)"), ("a_x", "a_x (trait)"), ("b_T", "b_T (mean)"))):
        q = pl[pl.n_sessions == 30].sort_values("n_subjects")
        ax.errorbar(q["n_subjects"] * (1 + 0.04 * j), q[f"{k}_coverage"],
                    yerr=C.yerr(q[f"{k}_coverage"], q[f"{k}_coverage_lo"], q[f"{k}_coverage_hi"]),
                    color=style.SERIES[j], marker="o", ms=3, label=lab)
    style.nominal(ax, 0.95)
    xaxis(ax)
    ax.set_ylim(0.6, 1.0)
    ax.set_ylabel("coverage of 95% CI (30 sessions)")
    ax.set_title("CI coverage")
    ax.legend(fontsize=5.5, loc="lower right")

    ax = axes[2]
    q = nu[nu.n_sessions == 30].sort_values("n_subjects")
    for j, (k, lab) in enumerate((("a_T", "a_T, n - G - 1 df"), ("a_x", "a_x, G - 2 df"), ("b_T", "b_T"))):
        ax.errorbar(q["n_subjects"] * (1 + 0.04 * j), q[f"{k}_reject"],
                    yerr=C.yerr(q[f"{k}_reject"], q[f"{k}_reject_lo"], q[f"{k}_reject_hi"]),
                    color=style.SERIES[j], marker="o", ms=3, label=lab)
    ax.plot(q["n_subjects"], q["a_x_reject_normal"], color=style.SERIES[1], ls=":", marker="x", ms=3,
            label="a_x, normal ref.")
    style.nominal(ax, 0.05)
    xaxis(ax)
    ax.set_ylabel("false-positive rate (null, 30 sessions)")
    ax.set_title("Null error rate")
    ax.legend(fontsize=5.5, loc="upper right")

    for ax, k, true, title, lab in ((axes[3], "sd_omega", SD_OM, "sd(omega)", "between-person SD of log var"),
                                    (axes[4], "rho", RHO, "corr(v, omega)", "location-scale correlation")):
        for j, s in enumerate(sessions):
            q = pl[pl.n_sessions == s].sort_values("n_subjects")
            ax.plot(q["n_subjects"], q[f"{k}_median"], color=style.SERIES[j], marker="o", ms=3, label=f"{s} sessions")
            style.band(ax, q["n_subjects"], q[f"{k}_q05"], q[f"{k}_q95"], style.SERIES[j], alpha=0.12)
        style.nominal(ax, true, label="planted")
        xaxis(ax)
        ax.set_ylabel(lab + " (median, 5-95%)")
        ax.set_title(title)
    axes[3].legend(fontsize=5.5, loc="upper right")
    axes[0].text(3.05, axes[0].get_ylim()[1], "MELS forced\n(gate refuses)", fontsize=5.5,
                 color=style.INK_SECONDARY, va="top")

    ax = axes[5]
    q = F[(F.scenario == "planted") & (F.fit == "mels") & (F.n_sessions == 30)]
    data = [np.exp(q.loc[q.n_subjects == G, "a_T"].dropna() / 2) for G in people]
    ax.boxplot(data, positions=range(len(people)), widths=0.5, showfliers=False,
               medianprops=dict(color=style.SERIES[0]), boxprops=dict(color=style.SERIES[0]),
               whiskerprops=dict(color=style.SERIES[0]), capprops=dict(color=style.SERIES[0]))
    ax.axhline(1.0, color=style.SERIES[1], lw=1.4, label="iid LMM (fixed at 1)")
    style.nominal(ax, np.exp(A_T / 2), label="planted")
    ax.set_xticks(range(len(people)), [str(p) for p in people])
    ax.set_xlabel("people (30 sessions)")
    ax.set_ylabel("SD ratio, treatment / baseline")
    ax.set_title("MELS vs iid LMM")
    ax.legend(fontsize=5.5, loc="lower right")

    ax = axes[6]
    h = m[m.scenario == "heterogeneous"].sort_values("n_subjects")
    if len(h):
        ax.errorbar(h["n_subjects"], h["a_T_reject"], yerr=C.yerr(h["a_T_reject"], h["a_T_reject_lo"],
                                                                   h["a_T_reject_hi"]),
                    color=style.SERIES[0], marker="o", ms=3, label="MELS Wald (common a_T)")
        ax.errorbar(h["n_subjects"] * 1.05, h["two_stage_a_T_reject"],
                    yerr=C.yerr(h["two_stage_a_T_reject"], h["two_stage_a_T_reject_lo"], h["two_stage_a_T_reject_hi"]),
                    color=style.SERIES[1], marker="s", ms=3, label="two-stage, G - 1 df")
    style.nominal(ax, 0.05)
    ax.set_xscale("log")
    ax.set_xticks([8, 20, 50], ["8", "20", "50"])
    ax.minorticks_off()
    ax.set_xlabel("people (30 sessions)")
    ax.set_ylabel("false-positive rate")
    ax.set_title(f"a_T varies by person (sd {HET_SD})")
    ax.legend(fontsize=5.5, loc="upper left")

    ax = axes[7]
    q = pl[pl.n_sessions == 30].sort_values("n_subjects")
    for j, (k, lab) in enumerate((("corr_isd_eb", "log iSD vs EB omega"), ("corr_eb_true", "EB omega vs planted"),
                                  ("corr_isd_true", "log iSD vs planted"))):
        ax.plot(q["n_subjects"], q[k], color=style.SERIES[j], marker="o", ms=3, label=lab)
    xaxis(ax)
    ax.set_ylim(0, 1)
    ax.set_ylabel("correlation across people (mean)")
    ax.set_title("iSD and EB scale")
    ax.legend(fontsize=5.5, loc="lower right")
    style.label_panels(axes)
    ctx.figure(fig, NAME)


if __name__ == "__main__":
    C.main(__import__(__name__))
