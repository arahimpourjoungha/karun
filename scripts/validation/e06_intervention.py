"""E6. Intervention effects and the time confound; early response; circular versus held-out selection.

Design
------
(a-c) Treatment versus time. :func:`helpers_intervention.make_study`: 8 people
x 20 sessions x 4 features, feature value = offset + drift(k) + effect x
treated + N(0, 1). Designs: *blocked* (everyone switches at session 9) and
*staggered* (switches spread evenly over sessions 5-13, the same mean).
Drift: none, linear (0.1 per session) or curved (``curvature = 0.5``, a U
shape spanning 2.5 units with its minimum at session 11, so that it is not
symmetric about the switch). Effect 0 (false-positive rate) or 0.5 (bias, coverage, power).
Estimators:

* naive per person: :func:`~precisionwear.intervention.phase_effects`
  (label permutation, ``p_perm``), the treatment - baseline difference;
* order-adjusted per person: :func:`~precisionwear.intervention.order_adjusted_effects`
  (linear time covariate);
* multilevel, linear time: :func:`~precisionwear.intervention.multilevel_phase_effect`
  ``time_model='linear'``;
* multilevel, free time course (stepped-wedge): ``time_model='period'``,
  refused (``UnidentifiedEffectError``) for the blocked design.

Coverage uses the estimator's own SE and residual df (t quantile).

(d) Early response. Simulator null preset (12 people x 24 sessions, switch
after 12; the 14 fNIRS region features are correlated through the shared
person x session effect). Per person, the count of features rising in the
first treatment session (one-sided p < .05) is judged two ways: a binomial
test against ``alpha x n_features`` (naive, assumes independent features) and
the rank among pseudo-switches inside the baseline (``p_vs_pseudo``). Null
studies give the calibration curve; studies with a planted dlPFC step of 1.0
(every treated person a responder, no delay) give power.

(e-f) Responsive-feature selection. ``make_study`` with 10 people x 24
sessions (switch after 12) and 60 features, of which 10 respond by 0.8 (or
none respond). :func:`~precisionwear.intervention.responsive_features`
(threshold 0.5 on the difference): per subject and fold the selection-half
estimate (circular) and the held-out estimate of the chosen set, each against
the planted mean effect of the features actually chosen (the fold's
selection is reconstructed with the module's own half-split). The circular
p value of the set chosen on all sessions (from
:func:`~precisionwear.intervention.track_features`) is set against the held-out
``p_heldout`` under the null.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats

import _common as C
from _common import style

NAME = "e06_intervention"
TITLE = "Intervention effects and the time confound"
OUTPUTS = {
    "e06_intervention.pdf/.png": "Figure E6: false positives under drift, bias and coverage by estimator and design, "
                                 "early response calibration, circular vs held-out selection.",
    "e06_confound.csv": "Per replicate x estimator x feature (or subject x feature): design, drift, planted effect, "
                        "estimate, se, df, p, refused flag.",
    "e06_confound_summary.csv": "Per design x drift x effect x estimator: rejection rate (Wilson CI), bias, coverage.",
    "e06_early.csv": "Per person: scenario, n_features, n_rise_p, naive binomial p, p_vs_pseudo, n_pseudo.",
    "e06_selection.csv": "Per subject x fold: scenario, n_selected, circular (selection-half) estimate, held-out "
                         "estimate, planted mean effect of the chosen set, held-out p.",
    "e06_selection_circular.csv": "Per subject: scenario, set chosen on all sessions, circular estimate and one-sided "
                                  "Welch p on the same sessions, planted mean effect of the set.",
}

DRIFTS = {"none": dict(drift=0.0, curvature=0.0), "linear": dict(drift=0.1, curvature=0.0),
          "curved": dict(drift=0.0, curvature=0.5)}
DESIGNS = {"blocked": [8] * 8, "staggered": list(np.round(np.linspace(4, 12, 8)).astype(int))}
ESTIMATORS = ("naive", "order_adjusted", "multilevel_linear", "multilevel_period")


def confound(arg) -> list[dict]:
    from helpers_intervention import make_study
    from precisionwear.intervention import (UnidentifiedEffectError, multilevel_phase_effect,
                                            order_adjusted_effects, phase_effects)
    design, drift, effect, seed = arg
    st = make_study(n_subjects=8, n_sessions=20, switch=DESIGNS[design], n_features=4, effect=effect,
                    **DRIFTS[drift], rng=seed)
    base = dict(design=design, drift=drift, effect=effect, seed=seed)
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pe = phase_effects(st, n_boot=50, n_perm=400, rng=seed)
        rows += [base | dict(estimator="naive", unit=f"{r.subject}/{r.measure}", estimate=r.difference,
                             se=np.nan, df=np.nan, p=r.p_perm, refused=False) for r in pe.itertuples()]
        oa = order_adjusted_effects(st)
        rows += [base | dict(estimator="order_adjusted", unit=f"{r.subject}/{r.measure}", estimate=r.estimate,
                             se=r.se, df=r.df, p=r.p, refused=False) for r in oa.itertuples()]
        for tm in ("linear", "period"):
            try:
                ml = multilevel_phase_effect(st, time_model=tm)
                rows += [base | dict(estimator=f"multilevel_{tm}", unit=r.measure, estimate=r.estimate, se=r.se,
                                     df=r.df, p=r.p, refused=False) for r in ml.itertuples()]
            except UnidentifiedEffectError:
                rows.append(base | dict(estimator=f"multilevel_{tm}", unit="", estimate=np.nan, se=np.nan,
                                        df=np.nan, p=np.nan, refused=True))
    return rows


def early(arg) -> pd.DataFrame:
    from precisionwear.intervention import early_response
    from precisionwear.simulate import MapEffects
    scenario, seed = arg
    fx = MapEffects(responsive=("dlPFC",))
    if scenario == "effect":
        fx.intervention, fx.responder_rate = 1.0, 1.0
    sim = C.brain_study(12, 24, seed, fx, n_baseline=12)
    er = early_response(sim.study, windows=(1,), modalities=["fnirs"], measures=None).summary
    er = er[er["task"] == "NBack"]
    naive = stats.binom.sf(er["n_rise_p"] - 1, er["n_features"], 0.05)
    return er.assign(scenario=scenario, seed=seed, p_naive=naive)[
        ["scenario", "seed", "subject", "n_features", "n_rise_p", "p_naive", "p_vs_pseudo", "n_pseudo"]]


def selection(arg) -> tuple[list[dict], list[dict]]:
    from helpers_intervention import make_study
    from precisionwear.intervention import responsive_features, track_features
    from precisionwear.intervention.tracking import _halves
    scenario, seed = arg
    eff = np.zeros(60)
    if scenario == "effect":
        eff[:10] = 0.8
    st = make_study(n_subjects=10, n_sessions=24, switch=12, n_features=60, effect=eff, rng=seed)
    sel = responsive_features(st, threshold=0.5)
    truth = pd.Series(eff, index=[f"f{f:02d}" for f in range(60)])
    rows, circ = [], []
    W = st.features.pivot_table(index="measure", columns=["subject", "session"], values="value")
    phase = st.sessions.set_index(["subject", "session"])["phase"]
    order = st.sessions.set_index(["subject", "session"])["order"]
    for sb, cv in sel.cv.groupby("subject"):
        X = W[sb]
        cols = sorted(X.columns, key=lambda s: order[(sb, s)])
        X = X[cols]
        trt = np.array([phase[(sb, s)] == "treatment" for s in cols])
        half = _halves(trt)
        for r in cv.itertuples():
            m = half == (r.fold - 1)
            d = X.loc[:, m].loc[:, trt[m]].mean(axis=1) - X.loc[:, m].loc[:, ~trt[m]].mean(axis=1)
            chosen = d.index[d >= 0.5]
            rows.append(dict(scenario=scenario, seed=seed, subject=sb, fold=r.fold, n_selected=r.n_selected,
                             circular=r.d_select, heldout=r.d_heldout, planted=truth[chosen].mean()
                             if len(chosen) else np.nan, p_heldout=r.p_heldout, check=len(chosen) == r.n_selected))
    tr = track_features(st, sel.selected)
    for sb, g in sel.selected.groupby("subject"):
        q = tr[tr["subject"] == sb].dropna(subset=["value"])
        a, b = q.loc[q["treated"], "value"], q.loc[~q["treated"], "value"]
        p = stats.ttest_ind(a, b, equal_var=False, alternative="greater").pvalue
        circ.append(dict(scenario=scenario, seed=seed, subject=sb, n_selected=len(g), circular=a.mean() - b.mean(),
                         p_circular=p, planted=truth[g["measure"]].mean()))
    return rows, circ


def run(ctx: C.Context) -> dict:
    reps = ctx.n(150, 3)
    jobs = [(d, dr, e, 20_000 + 10_000 * j + i) for j, (d, dr, e) in
            enumerate((d, dr, e) for d in DESIGNS for dr in DRIFTS for e in (0.0, 0.5)) for i in range(reps)]
    CF = pd.DataFrame([r for rows in ctx.map(confound, jobs, chunksize=4) for r in rows])
    ctx.table(CF, "e06_confound")
    S = confound_summary(CF)
    ctx.table(S, "e06_confound_summary")

    ne = ctx.n(60, 3)
    E = pd.concat(ctx.map(early, [(s, 30_000 + 1000 * j + i) for j, s in enumerate(("null", "effect"))
                                  for i in range(ne)]), ignore_index=True)
    ctx.table(E, "e06_early")

    ns = ctx.n(150, 4)
    out = ctx.map(selection, [(s, 40_000 + 1000 * j + i) for j, s in enumerate(("null", "effect")) for i in range(ns)])
    SEL = pd.DataFrame([r for rows, _ in out for r in rows])
    CIRC = pd.DataFrame([r for _, c in out for r in c])
    ctx.table(SEL, "e06_selection")
    ctx.table(CIRC, "e06_selection_circular")
    plot(ctx, S, E, SEL, CIRC)

    def get(design, drift, est, effect, col):
        q = S[(S.design == design) & (S.drift == drift) & (S.estimator == est) & (S.effect == effect)]
        return C.r4(q[col].iloc[0]) if len(q) else None

    fpr = {f"{d}/{dr}": {e: get(d, dr, e, 0.0, "reject") for e in ESTIMATORS} for d in DESIGNS for dr in DRIFTS}
    cov = {f"{d}/{dr}": {e: get(d, dr, e, 0.5, "coverage") for e in ESTIMATORS[1:]} for d in DESIGNS for dr in DRIFTS}
    bias = {f"{d}/{dr}": {e: get(d, dr, e, 0.5, "bias") for e in ESTIMATORS} for d in DESIGNS for dr in DRIFTS}
    en, ee = E[E.scenario == "null"], E[E.scenario == "effect"]
    sn, se_ = SEL[SEL.scenario == "null"].dropna(subset=["heldout"]), SEL[SEL.scenario == "effect"].dropna(subset=["heldout"])
    cn = CIRC[CIRC.scenario == "null"]
    return {"false_positive_rate": fpr, "coverage_effect_0.5": cov, "bias_effect_0.5": bias,
            "period_model_refused_blocked": bool(S[(S.design == "blocked") & (S.estimator == "multilevel_period")]["refused"].all()),
            "early_null_naive_fpr": C.r4((en["p_naive"] < 0.05).mean()),
            "early_null_pseudo_rate_p_le_0.1": C.r4((en["p_vs_pseudo"] <= 0.1 + 1e-9).mean()),
            "early_min_attainable_p": C.r4((1 / (en["n_pseudo"] + 1)).min()),
            "early_effect_pseudo_power_p_le_0.1": C.r4((ee["p_vs_pseudo"] <= 0.1 + 1e-9).mean()),
            "early_effect_naive_power": C.r4((ee["p_naive"] < 0.05).mean()),
            "selection_null_circular_mean": C.r4(sn["circular"].mean()),
            "selection_null_heldout_mean": C.r4(sn["heldout"].mean()),
            "selection_null_heldout_fpr": C.r4((sn["p_heldout"] < 0.05).mean()),
            "selection_null_circular_fpr": C.r4((cn["p_circular"] < 0.05).mean()),
            "selection_effect_circular_minus_planted": C.r4((se_["circular"] - se_["planted"]).mean()),
            "selection_effect_heldout_minus_planted": C.r4((se_["heldout"] - se_["planted"]).mean()),
            "selection_fold_reconstruction_ok": bool(SEL["check"].all())}


def confound_summary(CF: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (d, dr, e, est), g in CF.groupby(["design", "drift", "effect", "estimator"], sort=False):
        ok = g[~g["refused"]]
        row = dict(design=d, drift=dr, effect=e, estimator=est, refused=bool(g["refused"].all()), n=len(ok))
        if len(ok):
            r = C.rate(ok["p"] < 0.05)
            t = stats.t.ppf(0.975, ok["df"])
            cover = (ok["estimate"] - e).abs() <= t * ok["se"]
            row |= dict(reject=r["rate"], reject_lo=r["lo"], reject_hi=r["hi"], bias=(ok["estimate"] - e).mean(),
                        bias_sd=ok["estimate"].std(), coverage=cover.mean() if ok["se"].notna().any() else np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


LABELS = {"naive": "naive per person", "order_adjusted": "order-adjusted", "multilevel_linear": "multilevel, linear",
          "multilevel_period": "multilevel, period"}


def plot(ctx, S, E, SEL, CIRC) -> None:
    import matplotlib.pyplot as plt
    style.use()
    fig = plt.figure(figsize=(style.WIDTH, 4.6), layout="constrained")
    gs = fig.add_gridspec(2, 6)
    axes = [fig.add_subplot(gs[0, 0:2]), fig.add_subplot(gs[0, 2:4]), fig.add_subplot(gs[0, 4:6]),
            fig.add_subplot(gs[1, 0:2]), fig.add_subplot(gs[1, 2:4]), fig.add_subplot(gs[1, 4:6])]
    drifts = list(DRIFTS)
    for ax, (col, ylab, title, eff) in zip(axes[:3], (
            ("reject", "P(p < .05), no effect", "False positives under drift", 0.0),
            ("bias", "bias (effect 0.5)", "Bias", 0.5),
            ("coverage", "95% CI coverage (effect 0.5)", "Coverage", 0.5))):
        width = 0.11
        k = 0
        for d, mk in (("blocked", "o"), ("staggered", "s")):
            for j, est in enumerate(ESTIMATORS):
                if col == "coverage" and est == "naive":
                    continue
                q = S[(S.design == d) & (S.estimator == est) & (S.effect == eff)].set_index("drift").reindex(drifts)
                x = np.arange(3) + (k - 3.5) * width
                k += 1
                if q["refused"].all():
                    ax.scatter(x, np.full(3, 0.0 if col != "coverage" else 0.5), marker="x", s=12,
                               color=style.SERIES[j], lw=0.8)
                    continue
                y = q[col].to_numpy(float)
                kw = dict(color=style.SERIES[j], marker=mk, ms=3.2, lw=0, mfc="white" if d == "staggered" else None)
                if col == "reject":
                    ax.errorbar(x, y, yerr=C.yerr(y, q["reject_lo"], q["reject_hi"]), elinewidth=0.8, **kw)
                else:
                    ax.plot(x, y, **kw)
        ax.set_xticks(range(3), drifts)
        ax.set_xlabel("drift")
        ax.set_ylabel(ylab)
        ax.set_title(title)
        if col == "reject":
            style.nominal(ax, 0.05)
            ax.set_yscale("symlog", linthresh=0.05)
            ax.set_yticks([0, 0.05, 0.2, 0.5, 1], ["0", ".05", ".2", ".5", "1"])
            ax.set_ylim(-0.005, 1.1)
            ax.minorticks_off()
        elif col == "bias":
            ax.axhline(0, color=style.TRUTH, ls="--", lw=0.8)
        else:
            style.nominal(ax, 0.95)
            ax.set_ylim(0.4, 1.02)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=style.SERIES[j], marker="o", lw=0, ms=3.5, label=LABELS[e])
               for j, e in enumerate(ESTIMATORS)]
    handles += [Line2D([], [], color=style.INK_SECONDARY, marker="o", lw=0, ms=3.5, label="blocked"),
                Line2D([], [], color=style.INK_SECONDARY, marker="s", mfc="white", lw=0, ms=3.5, label="staggered"),
                Line2D([], [], color=style.INK_SECONDARY, marker="x", lw=0, ms=3.5, label="refused")]
    fig.legend(handles=handles, loc="outside upper center", ncol=7, fontsize=6)

    ax = axes[3]
    en = E[E.scenario == "null"]
    u = np.sort(np.unique(np.r_[en["p_vs_pseudo"], 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]))
    ax.step(u, [(en["p_vs_pseudo"] <= v + 1e-9).mean() for v in u], where="post", color=style.SERIES[0],
            label="pseudo-switch rank")
    ax.step(u, [(en["p_naive"] <= v).mean() for v in u], where="post", color=style.SERIES[1],
            label="binomial count test")
    ee = E[E.scenario == "effect"]
    ax.step(u, [(ee["p_vs_pseudo"] <= v + 1e-9).mean() for v in u], where="post", color=style.SERIES[0], ls=":",
            label="pseudo-switch, dlPFC step 1.0")
    style.identity(ax, 0, 1)
    ax.set_xlabel("nominal level")
    ax.set_ylabel("P(p ≤ level)")
    ax.set_title("Early response (null)")
    ax.legend(loc="lower right", fontsize=5.5)

    ax = axes[4]
    pos = 0
    ticks = []
    for sc in ("null", "effect"):
        q = SEL[SEL.scenario == sc].dropna(subset=["heldout", "planted"])
        for col, c in (("circular", style.SERIES[1]), ("heldout", style.SERIES[0])):
            d = (q[col] - q["planted"]).to_numpy()
            parts = ax.violinplot([d], positions=[pos], showextrema=False, widths=0.8)
            parts["bodies"][0].set_facecolor(c)
            parts["bodies"][0].set_alpha(0.6)
            parts["bodies"][0].set_edgecolor("none")
            ax.plot([pos - 0.3, pos + 0.3], [np.mean(d)] * 2, color=style.INK, lw=1)
            ticks.append((pos, f"{'circular' if col == 'circular' else 'held-out'}\n{sc}"))
            pos += 1
        pos += 0.5
    ax.axhline(0, color=style.TRUTH, ls="--", lw=0.8)
    ax.set_xticks([p for p, _ in ticks], [t for _, t in ticks], fontsize=6)
    ax.set_ylabel("estimate - planted effect of set")
    ax.set_title("Selection: circular vs held-out")

    ax = axes[5]
    sn = SEL[SEL.scenario == "null"].dropna(subset=["p_heldout"])
    cn = CIRC[CIRC.scenario == "null"].dropna(subset=["p_circular"])
    u = np.linspace(0, 1, 101)
    ax.plot(u, [(sn["p_heldout"] <= v).mean() for v in u], color=style.SERIES[0], label="held-out p")
    ax.plot(u, [(cn["p_circular"] <= v).mean() for v in u], color=style.SERIES[1], label="circular p")
    style.identity(ax, 0, 1)
    ax.set_xlabel("nominal level")
    ax.set_ylabel("P(p ≤ level)")
    ax.set_title("Selection p values (null)")
    ax.legend(loc="lower right", fontsize=5.5)
    style.label_panels(axes)
    ctx.figure(fig, NAME)


if __name__ == "__main__":
    C.main(__import__(__name__))
