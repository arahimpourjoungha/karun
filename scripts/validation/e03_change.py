"""E3. Change detection: calibration under the null, power for steps and drifts, step location.

Design
------
Simulated studies of 12 people (the simulator's fNIRS activation maps, 31
channels; null preset variance components, so one channel's within-person
session-to-session SD is sqrt(0.25 + 1) = 1.12) analysed with
:func:`~karun.longitudinal.change_detection` (``n_perm`` label
permutations, ``min_shift = 3``, order axis). The unit is a person x channel
series; rates are averaged within person first and their 95% intervals are
t intervals over people, because the channels of one person share the
person x session noise.

(a) Null calibration, 8-32 sessions: share of series with permutation
``p_change < 0.05`` (nominal 5%) against the share for which the
unconditional BIC choice is not the constant model (the naive rule).

(b) Power against step size: every person steps by ``delta`` (0-1.5 map
units, all channels) at a session drawn uniformly in the middle 30-70% of the
series; 12 and 24 sessions. Detection is ``p_change < 0.05``; "classified" is
detection *and* the BIC choice being a step.

(c) Power against drift: linear growth of 0-0.5 units per week (sessions are
about 3 days apart); classified = detected and BIC choice a trend.

(d) Step location: for steps of 1.0 and 1.5 units, the reported last
pre-step session minus the planted one, among detected step series.

(a-d) use the default AR(1) null; the simulator's session noise is
independent, so it and the shuffle null should agree there.

(e, f) Serial dependence. The simulator has no residual autocorrelation, so
a focused generator is used: one replicate is a study of 40 series of 12 or
24 sessions of a stationary AR(1) process (rho = 0, 0.3, 0.6, 0.8; marginal
SD 1), either all without change (e: false-positive rate) or all with a step
of 1.5 marginal SD at a session drawn uniformly in the middle 30-70% (f:
detection). Each series is tested against the shuffle null and against the
AR(1) null with the coefficient pooled over the study's 40 series
(:func:`~karun.longitudinal.change.pooled_ar1_rho`, as ``change_detection``
does by default). Rates are averaged within a study; intervals are t
intervals over studies.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import _common as C
from _common import ACTIVATION, style

NAME = "e03_change"
TITLE = "Change detection calibration and power"
OUTPUTS = {
    "e03_change.pdf/.png": "Figure E3: false-positive rate vs nominal (permutation vs naive BIC), power vs step size "
                           "and vs drift, step-location error.",
    "e03_series.csv": "Per person x scenario: scenario (null/step/drift), n_sessions, effect size, rate of p<.05 "
                      "detection, naive BIC rate, correct-model rate, n_series.",
    "e03_location.csv": "Per detected step series: n_sessions, step size, reported minus planted last pre-step session.",
    "e03_rates.csv": "Per scenario x n_sessions x effect: mean rate over people with 95% t interval for detection, "
                     "naive BIC and correct classification.",
    "e03_serial.csv": "Per study under AR(1) noise: n_sessions, rho, scenario (null/step), pooled rho estimate, "
                      "rejection rate with the shuffle and with the AR(1) null.",
    "e03_serial_rates.csv": "Per n_sessions x rho x scenario x null: mean rejection rate over studies, 95% t interval.",
}

SERIAL_RHO = (0.0, 0.3, 0.6, 0.8)
SERIAL_STEP = 1.5

N_PERM = 500


def one(arg) -> tuple[pd.DataFrame, pd.DataFrame]:
    from karun.longitudinal import change_detection
    from karun.simulate import MapEffects
    scenario, n_sessions, size, seed = arg
    fx = MapEffects(responsive=("dlPFC",))
    if scenario == "step":
        fx.change_prob, fx.change_size, fx.change_size_sd = 1.0, size, 0.0
    elif scenario == "drift":
        fx.growth = size
    sim = C.brain_study(12, n_sessions, seed, fx)
    cd = change_detection(sim.study, ACTIVATION, n_perm=N_PERM, rng=seed)
    want = {"null": "constant", "step": "step", "drift": "trend"}[scenario]
    cd = cd.assign(sig=cd["p_change"] < 0.05, naive=cd["model_bic"] != "constant",
                   correct=(cd["p_change"] < 0.05) & (cd["model_bic"] == want))
    per = (cd.groupby("subject").agg(detect=("sig", "mean"), naive=("naive", "mean"), correct=("correct", "mean"),
                                      n_series=("sig", "size")).reset_index()
           .assign(scenario=scenario, n_sessions=n_sessions, size=size, seed=seed))
    loc = pd.DataFrame()
    if scenario == "step":
        planted = sim.truth.maps[ACTIVATION].subjects.set_index("subject")["change_session"]
        hit = cd[cd["sig"] & (cd["model_bic"] == "step")]
        loc = pd.DataFrame({"n_sessions": n_sessions, "size": size, "seed": seed, "subject": hit["subject"],
                            "error": pd.to_numeric(hit["step_after"]).to_numpy() - (hit["subject"].map(planted) - 1)
                            .to_numpy()})
    return per, loc


def serial(arg) -> dict:
    from karun.longitudinal.change import ar1_series, change_test, pooled_ar1_rho
    n, rho, scenario, seed = arg
    rng = np.random.default_rng(seed)
    Y = ar1_series(rho, n, 40, rng) * np.sqrt(1 - rho**2)          # marginal SD 1
    if scenario == "step":
        for i in range(len(Y)):
            m = rng.integers(int(np.ceil(0.3 * n)), int(np.floor(0.7 * n)) + 1)
            Y[i, m:] += SERIAL_STEP
    t = np.arange(n, dtype=float)
    r = pooled_ar1_rho([(y, t) for y in Y])
    p_sh = [change_test(y, t, null="shuffle", n_perm=N_PERM, rng=rng)[0] for y in Y]
    p_ar = [change_test(y, t, null="ar1", rho=r, n_perm=N_PERM, rng=rng)[0] for y in Y]
    return dict(n_sessions=n, rho=rho, scenario=scenario, seed=seed, rho_hat=r,
                shuffle=float(np.mean(np.array(p_sh) < 0.05)), ar1=float(np.mean(np.array(p_ar) < 0.05)))


def run(ctx: C.Context) -> dict:
    k_null, k_eff = ctx.n(24, 2), ctx.n(8, 1)
    jobs = [("null", n, 0.0, 5000 + 100 * n + r) for n in (8, 12, 16, 24, 32) for r in range(k_null)]
    jobs += [("step", n, d, 6000 + 1000 * j + 100 * n + r) for n in (12, 24)
             for j, d in enumerate((0.25, 0.5, 0.75, 1.0, 1.5)) for r in range(k_eff)]
    jobs += [("drift", n, g, 7000 + 1000 * j + 100 * n + r) for n in (12, 24)
             for j, g in enumerate((0.05, 0.1, 0.2, 0.3, 0.5)) for r in range(k_eff)]
    out = ctx.map(one, jobs)
    k_ser = ctx.n(40, 3)
    sjobs = [(n, rho, sc, 9000 + 1000 * i + 100 * n + 10 * (sc == "step") + r * 7919)
             for i, rho in enumerate(SERIAL_RHO) for n in (12, 24) for sc in ("null", "step") for r in range(k_ser)]
    SR = pd.DataFrame(ctx.map(serial, sjobs))
    ctx.table(SR, "e03_serial")
    srates = []
    for (n, rho, sc), g in SR.groupby(["n_sessions", "rho", "scenario"]):
        for nl in ("shuffle", "ar1"):
            m = C.mean_ci(g[nl])
            srates.append(dict(n_sessions=n, rho=rho, scenario=sc, null=nl, rate=m["mean"], lo=m["lo"], hi=m["hi"],
                               n_studies=len(g), rho_hat=g["rho_hat"].mean()))
    SRR = pd.DataFrame(srates)
    ctx.table(SRR, "e03_serial_rates")
    S = pd.concat([o[0] for o in out], ignore_index=True)
    L = pd.concat([o[1] for o in out], ignore_index=True)
    ctx.table(S, "e03_series")
    ctx.table(L, "e03_location")
    rates = []
    for (sc, n, d), g in S.groupby(["scenario", "n_sessions", "size"]):
        row = dict(scenario=sc, n_sessions=n, size=d, n_people=len(g), n_series=int(g["n_series"].sum()))
        for col in ("detect", "naive", "correct"):
            m = C.mean_ci(g[col])
            row |= {col: m["mean"], f"{col}_lo": m["lo"], f"{col}_hi": m["hi"]}
        rates.append(row)
    R = pd.DataFrame(rates)
    # power curves start from the null rate at the same length
    R0 = R[(R.scenario == "null") & R.n_sessions.isin([12, 24])]
    R = pd.concat([R, R0.assign(scenario="step"), R0.assign(scenario="drift")], ignore_index=True)
    ctx.table(R, "e03_rates")
    plot(ctx, R, L, SRR)

    null = R[R.scenario == "null"].set_index("n_sessions")
    step = R[R.scenario == "step"].set_index(["n_sessions", "size"])
    drift = R[R.scenario == "drift"].set_index(["n_sessions", "size"])
    Lb = L[L["size"] >= 1.0]
    return {"fpr_perm_by_sessions": {int(n): C.r4(v) for n, v in null["detect"].items()},
            "fpr_naive_bic_by_sessions": {int(n): C.r4(v) for n, v in null["naive"].items()},
            "power_step_1.0": {int(n): C.r4(step.loc[(n, 1.0), "detect"]) for n in (12, 24)},
            "step_classified_as_step_1.0": {int(n): C.r4(step.loc[(n, 1.0), "correct"]) for n in (12, 24)},
            "power_drift_0.2_per_week": {int(n): C.r4(drift.loc[(n, 0.2), "detect"]) for n in (12, 24)},
            "drift_classified_as_trend_0.2": {int(n): C.r4(drift.loc[(n, 0.2), "correct"]) for n in (12, 24)},
            "step_location_exact": {int(n): C.r4((g["error"] == 0).mean()) for n, g in Lb.groupby("n_sessions")},
            "step_location_within_1": {int(n): C.r4((g["error"].abs() <= 1).mean()) for n, g in Lb.groupby("n_sessions")},
            "serial": {f"{sc}_{nl}_n{int(n)}_rho{rho}": C.r4(v) for (sc, nl, n, rho), v in
                       SRR.set_index(["scenario", "null", "n_sessions", "rho"])["rate"].items()},
            "serial_rho_hat": {f"n{int(n)}_rho{rho}": C.r4(v) for (n, rho), v in
                               SRR[SRR.scenario == "null"].groupby(["n_sessions", "rho"])["rho_hat"].mean().items()}}


def plot(ctx, R, L, SRR) -> None:
    fig, axes = style.figure(2, 3, height=4.4)
    ax = axes[0]
    q = R[R.scenario == "null"].sort_values("n_sessions")
    for col, c, name in (("detect", style.SERIES[0], "test p < .05"), ("naive", style.SERIES[1], "BIC picks change")):
        ax.errorbar(q["n_sessions"], q[col], yerr=C.yerr(q[col], q[f"{col}_lo"], q[f"{col}_hi"]), color=c,
                    marker="o", ms=3, label=name)
    style.nominal(ax, 0.05, label="nominal 5%")
    ax.set_yscale("log")
    ax.set_yticks([0.02, 0.05, 0.1, 0.2, 0.5], ["0.02", "0.05", "0.1", "0.2", "0.5"])
    ax.minorticks_off()
    ax.set_xlabel("sessions per person")
    ax.set_ylabel("false-positive rate (null)")
    ax.set_title("Calibration")
    ax.legend(loc="center right", fontsize=5.5)

    for ax, sc, xlab, title in ((axes[1], "step", "step size (map units; noise SD 1.12)", "Power: step"),
                                (axes[2], "drift", "drift (map units per week)", "Power: drift")):
        for j, n in enumerate((12, 24)):
            q = R[(R.scenario == sc) & (R.n_sessions == n)].sort_values("size")
            ax.errorbar(q["size"], q["detect"], yerr=C.yerr(q["detect"], q["detect_lo"], q["detect_hi"]),
                        color=style.SERIES[j], marker="o", ms=3, label=f"{n} sessions: detected")
            ax.plot(q["size"], q["correct"], color=style.SERIES[j], ls=":", marker="s", ms=2.5, mfc="white",
                    label=f"{n}: and BIC = {sc if sc == 'step' else 'trend'}")
        style.nominal(ax, 0.05)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel(xlab)
        ax.set_ylabel("share of series")
        ax.set_title(title)
        if sc == "step":
            ax.legend(loc="upper left", fontsize=5.2)

    ax = axes[3]
    bins = np.arange(-6.5, 7.5)
    for j, n in enumerate((12, 24)):
        e = L[(L["n_sessions"] == n) & (L["size"] >= 1.0)]["error"]
        if len(e):
            h, _ = np.histogram(e, bins)
            ax.bar(bins[:-1] + 0.5 + (j - 0.5) * 0.4, h / h.sum(), width=0.38, color=style.SERIES[j],
                   label=f"{n} sessions (n = {len(e)})")
    ax.axvline(0, color=style.TRUTH, ls="--", lw=0.8)
    ax.set_xlim(-6, 6)
    ax.set_xlabel("reported - planted step (sessions)")
    ax.set_ylabel("share of detected steps")
    ax.set_title("Step location, size ≥ 1")
    ax.legend(loc="upper right", fontsize=5.5)

    for ax, sc, ylab, title in ((axes[4], "null", "false-positive rate (no change)", "Serial correlation: null"),
                                (axes[5], "step", f"detected (step {SERIAL_STEP} SD)", "Serial correlation: step")):
        for j, n in enumerate((12, 24)):
            for nl, ls, name in (("ar1", "-", "AR(1) null"), ("shuffle", "--", "shuffle")):
                q = SRR[(SRR.scenario == sc) & (SRR.n_sessions == n) & (SRR.null == nl)].sort_values("rho")
                ax.errorbar(q["rho"], q["rate"], yerr=C.yerr(q["rate"], q["lo"], q["hi"]), color=style.SERIES[j],
                            ls=ls, marker="o" if nl == "ar1" else "s", ms=3, mfc="white" if nl == "shuffle" else None,
                            label=f"{n} sessions, {name}")
        if sc == "null":
            style.nominal(ax, 0.05, label="nominal 5%")
        ax.set_ylim(0, 1.02 if sc == "step" else None)
        ax.set_xticks(SERIAL_RHO)
        ax.set_xlabel("residual autocorrelation (lag 1)")
        ax.set_ylabel(ylab)
        ax.set_title(title)
        if sc == "null":
            ax.legend(loc="upper left", fontsize=5.2)
    style.label_panels(axes)
    ctx.figure(fig, NAME)


if __name__ == "__main__":
    C.main(__import__(__name__))
