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
    "e03_robust.csv": "Robustness of the AR(1) reference, one row per series: arm (het_person, het_channel, mixture, "
                      "pool_size, irregular, spatial), setting, n_sessions, study seed, person, channel, the series' "
                      "true rho, whether it carries a planted step, the pooled rho estimate, and the AR(1) and "
                      "shuffle p values (shuffle only where computed).",
    "e03_robust_rates.csv": "Per arm x setting x n_sessions x group: mean rate over studies with a 95% t interval "
                            "(the study is the unit), number of studies.",
    "e03_robust.pdf/.png": "Figure E3 (robustness): calibration of the AR(1) reference when rho varies between "
                           "people or channels, when some series change, against the number of series pooled, "
                           "with irregular spacing, and with spatially and serially correlated channels.",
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


HET_CHANNEL_RHO = (0.1, 0.3, 0.5, 0.7)
POOL_SIZES = (4, 6, 8, 10, 20, 40)


def _ar1_rows(rhos: np.ndarray, n: int, rng: np.random.Generator, innov: np.ndarray | None = None) -> np.ndarray:
    """Stationary AR(1) series, one per entry of ``rhos``, scaled to marginal SD 1. ``innov`` (series x n) overrides
    the independent standard-normal innovations, e.g. to correlate them across channels."""
    e = rng.standard_normal((len(rhos), n)) if innov is None else innov
    y = np.empty_like(e)
    y[:, 0] = e[:, 0] / np.sqrt(1 - rhos**2)
    for i in range(1, n):
        y[:, i] = rhos * y[:, i - 1] + e[:, i]
    return y * np.sqrt(1 - rhos**2)[:, None]


def robust(arg) -> pd.DataFrame:
    """One simulated study for the robustness arms of the AR(1) reference; one row per series."""
    from karun.longitudinal.change import change_test, pooled_ar1_rho
    arm, setting, n, seed = arg
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float)
    person = np.repeat(np.arange(10), 4)
    channel = np.tile(np.arange(4), 10)
    step = np.zeros(40, bool)
    if arm == "het_person":                       # each person has their own rho, shared by their eight channels
        person, channel = np.repeat(np.arange(10), 8), np.tile(np.arange(8), 10)
        rho, step = rng.uniform(0.0, 0.8, 10)[person], np.zeros(80, bool)
    elif arm == "het_channel":                    # each channel has its own rho, shared across people
        rho = np.asarray(HET_CHANNEL_RHO)[channel]
    elif arm == "mixture":                        # common rho; a quarter of the series carry a real step
        rho = np.full(40, float(setting))
        step[rng.choice(40, 10, replace=False)] = True
    elif arm == "pool_size":                      # only `setting` series inform the pooled rho
        k = int(setting)
        rho = np.full(k, 0.6)
        person, channel, step = np.arange(k), np.zeros(k, int), np.zeros(k, bool)
    elif arm == "irregular":                      # CAR(1) in days, sessions 1-7 days apart, tested on session order
        rho = np.full(40, np.nan)
    elif arm == "spatial":                        # 10 people x 8 channels 10 mm apart; AR(1) 0.5 over sessions
        L = float(setting)
        person, channel = np.repeat(np.arange(10), 8), np.tile(np.arange(8), 10)
        rho, step = np.full(80, 0.5), np.zeros(80, bool)
    else:
        raise ValueError(arm)
    if arm == "irregular":
        Y = np.empty((40, n))
        for i in range(40):
            gaps = rng.integers(1, 8, n - 1)
            phi = 0.85 ** gaps
            y = np.empty(n)
            y[0] = rng.standard_normal()
            for j in range(1, n):
                y[j] = phi[j - 1] * y[j - 1] + np.sqrt(1 - phi[j - 1] ** 2) * rng.standard_normal()
            Y[i] = y
    elif arm == "spatial":
        d = np.abs(np.subtract.outer(np.arange(8), np.arange(8))) * 10.0
        S = np.exp(-d / L) if L > 0 else np.eye(8)
        Lc = np.linalg.cholesky(S)
        innov = np.concatenate([(Lc @ rng.standard_normal((8, n))) for _ in range(10)])
        Y = _ar1_rows(rho, n, rng, innov)
    else:
        Y = _ar1_rows(rho, n, rng)
    for i in np.flatnonzero(step):
        m = rng.integers(int(np.ceil(0.3 * n)), int(np.floor(0.7 * n)) + 1)
        Y[i, m:] += SERIAL_STEP
    r = pooled_ar1_rho([(y, t) for y in Y])
    p_ar = np.array([change_test(y, t, null="ar1", rho=r, n_perm=N_PERM, rng=rng)[0] for y in Y])
    p_sh = (np.array([change_test(y, t, null="shuffle", n_perm=N_PERM, rng=rng)[0] for y in Y])
            if arm in ("het_person", "het_channel", "irregular") else np.full(len(Y), np.nan))
    # pooling within the group that shares rho: by person (8 channels) or by channel (10 people)
    p_grp = np.full(len(Y), np.nan)
    if arm in ("het_person", "het_channel"):
        key = person if arm == "het_person" else channel
        for k in np.unique(key):
            idx = np.flatnonzero(key == k)
            rk = pooled_ar1_rho([(Y[i], t) for i in idx])
            for i in idx:
                p_grp[i] = change_test(Y[i], t, null="ar1", rho=rk, n_perm=N_PERM, rng=rng)[0]
    return pd.DataFrame(dict(arm=arm, setting=setting, n_sessions=n, seed=seed, person=person, channel=channel,
                             rho=rho, step=step, rho_hat=r, p_ar1=p_ar, p_group=p_grp, p_shuffle=p_sh))


def robust_rates(D: pd.DataFrame) -> pd.DataFrame:
    """Rates per study first, then a t interval over studies (the study is the unit of replication)."""
    from scipy.stats import false_discovery_control
    per_study = []
    for (arm, setting, n, seed), g in D.groupby(["arm", "setting", "n_sessions", "seed"]):
        base = dict(arm=arm, setting=setting, n_sessions=n, seed=seed)
        rej = g["p_ar1"] < 0.05
        if arm in ("het_person", "het_channel"):
            band = pd.cut(g["rho"], [-0.01, 0.2, 0.4, 0.6, 0.8], labels=["0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8"])
            for b, h in g.groupby(band, observed=True):
                per_study.append(base | dict(group=f"rho {b}: AR(1)", rate=float((h["p_ar1"] < 0.05).mean())))
                per_study.append(base | dict(group=f"rho {b}: AR(1) by group", rate=float((h["p_group"] < 0.05).mean())))
                per_study.append(base | dict(group=f"rho {b}: shuffle", rate=float((h["p_shuffle"] < 0.05).mean())))
        elif arm == "mixture":
            per_study.append(base | dict(group="null series", rate=float(rej[~g["step"]].mean())))
            per_study.append(base | dict(group="stepped series", rate=float(rej[g["step"]].mean())))
            per_study.append(base | dict(group="rho_hat", rate=float(g["rho_hat"].iloc[0])))
        elif arm == "pool_size":
            per_study.append(base | dict(group="null series", rate=float(rej.mean())))
        elif arm == "irregular":
            per_study.append(base | dict(group="AR(1)", rate=float(rej.mean())))
            per_study.append(base | dict(group="shuffle", rate=float((g["p_shuffle"] < 0.05).mean())))
        elif arm == "spatial":
            any_raw = g.groupby("person")["p_ar1"].apply(lambda p: bool((p < 0.05).any()))
            any_bh = g.groupby("person")["p_ar1"].apply(lambda p: bool((false_discovery_control(p) < 0.05).any()))
            per_study.append(base | dict(group="per test", rate=float(rej.mean())))
            per_study.append(base | dict(group="per person, any channel", rate=float(any_raw.mean())))
            per_study.append(base | dict(group="per person, any after BH", rate=float(any_bh.mean())))
    P = pd.DataFrame(per_study)
    out = []
    for (arm, setting, n, grp), g in P.groupby(["arm", "setting", "n_sessions", "group"]):
        m = C.mean_ci(g["rate"])
        out.append(dict(arm=arm, setting=setting, n_sessions=n, group=grp, rate=m["mean"], lo=m["lo"], hi=m["hi"],
                        n_studies=len(g)))
    return pd.DataFrame(out)


def plot_robust(ctx, RR: pd.DataFrame) -> None:
    fig, axes = style.figure(2, 3, height=4.4)

    def get(arm, n, group, setting=None):
        q = RR[(RR.arm == arm) & (RR.n_sessions == n) & (RR.group == group)]
        return q if setting is None else q[q.setting == setting]

    for ax, arm, title in ((axes[0], "het_person", "rho varies between people"),
                           (axes[1], "het_channel", "rho varies between channels")):
        bands = ["0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8"]
        grp_name = "pooled within person" if arm == "het_person" else "pooled within channel"
        for k, (nl, ls, mk, name) in enumerate((("AR(1)", "-", "o", "AR(1), pooled over study"),
                                                 ("AR(1) by group", "-.", "D", f"AR(1), {grp_name}"),
                                                 ("shuffle", "--", "s", "shuffle"))):
            q = pd.concat([get(arm, 24, f"rho {b}: {nl}") for b in bands])
            x = [bands.index(g.split()[1].rstrip(":")) for g in q["group"]]
            ax.errorbar(x, q["rate"], yerr=C.yerr(q["rate"], q["lo"], q["hi"]), color=style.SERIES[k], ls=ls,
                        marker=mk, ms=3, mfc="white" if nl == "shuffle" else None, label=name)
        ax.set_ylim(0, None)
        style.nominal(ax, 0.05)
        ax.set_xticks(range(4), bands)
        ax.set_xlabel("true lag-1 autocorrelation of the series")
        ax.set_ylabel("false-positive rate")
        ax.set_title(f"{title} (24 sessions)")
        if arm == "het_person":
            ax.legend(loc="upper left", fontsize=5.2)

    ax = axes[2]
    for j, n in enumerate((12, 24)):
        for grp, ls, mk in (("null series", "-", "o"), ("stepped series", ":", "s")):
            q = get("mixture", n, grp).sort_values("setting")
            ax.errorbar(q["setting"].astype(float), q["rate"], yerr=C.yerr(q["rate"], q["lo"], q["hi"]),
                        color=style.SERIES[j], ls=ls, marker=mk, ms=3, label=f"{n} sessions, {grp}")
    style.nominal(ax, 0.05)
    ax.set_xlabel("common autocorrelation")
    ax.set_xticks([0.3, 0.6])
    ax.set_ylim(0, 1.0)
    ax.set_xlim(0.2, 0.7)
    ax.set_ylabel("share of series detected")
    ax.set_title("A quarter of series change")
    ax.legend(loc="upper right", fontsize=5.2)

    ax = axes[3]
    q = get("pool_size", 12, "null series").assign(k=lambda d: d["setting"].astype(int)).sort_values("k")
    ax.errorbar(q["k"], q["rate"], yerr=C.yerr(q["rate"], q["lo"], q["hi"]), color=style.SERIES[0], marker="o", ms=3,
                label="12 sessions, rho 0.6")
    style.nominal(ax, 0.05, label="nominal 5%")
    ax.axvline(10, color=style.INK_MUTED, ls=":", lw=0.8, label="package warns below 10")
    ax.set_ylim(0, None)
    ax.set_xscale("log")
    ax.set_xticks(POOL_SIZES, [str(k) for k in POOL_SIZES])
    ax.minorticks_off()
    ax.set_xlabel("series pooled to estimate rho")
    ax.set_ylabel("false-positive rate")
    ax.set_title("Number of series pooled")
    ax.legend(loc="upper right", fontsize=5.2)

    ax = axes[4]
    for j, n in enumerate((12, 24)):
        for k, nl in enumerate(("AR(1)", "shuffle")):
            q = get("irregular", n, nl)
            x = j + (k - 0.5) * 0.36
            ax.bar(x, q["rate"], width=0.34, color=style.SERIES[k], label=nl if j == 0 else None)
            ax.errorbar(x, q["rate"], yerr=C.yerr(q["rate"], q["lo"], q["hi"]), color=style.TRUTH, ls="none", lw=0.8)
    style.nominal(ax, 0.05)
    ax.set_xticks([0, 1], ["12 sessions", "24 sessions"])
    ax.set_ylim(0, None)
    ax.set_ylabel("false-positive rate")
    ax.set_title("Irregular spacing (CAR(1) in days)")
    ax.legend(loc="upper left", fontsize=5.2)

    ax = axes[5]
    groups = ("per test", "per person, any channel", "per person, any after BH")
    for k, L in enumerate((0.0, 20.0)):
        for j, grp in enumerate(groups):
            q = get("spatial", 24, grp, L)
            x = j + (k - 0.5) * 0.36
            ax.bar(x, q["rate"], width=0.34, color=style.SERIES[k],
                   label=("independent channels" if L == 0 else f"spatial L = {L:.0f} mm") if j == 0 else None)
            ax.errorbar(x, q["rate"], yerr=C.yerr(q["rate"], q["lo"], q["hi"]), color=style.TRUTH, ls="none", lw=0.8)
    style.nominal(ax, 0.05)
    ax.set_xticks(range(3), ["per test", "per person:\nany channel", "per person:\nany after BH"])
    ax.set_ylim(0, None)
    ax.set_ylabel("false-positive rate")
    ax.set_title("8 channels, rho 0.5, 24 sessions")
    ax.legend(loc="upper left", fontsize=5.2)
    style.label_panels(axes)
    ctx.figure(fig, "e03_robust")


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
    k_rob = ctx.n(60, 3)
    cells = [("het_person", "U(0, 0.8)", n) for n in (12, 24)] + [("het_channel", "0.1/0.3/0.5/0.7", n) for n in (12, 24)]
    cells += [("mixture", r, n) for r in (0.3, 0.6) for n in (12, 24)]
    cells += [("pool_size", k, 12) for k in POOL_SIZES]
    cells += [("irregular", "0.85 per day, gaps 1-7 d", n) for n in (12, 24)]
    cells += [("spatial", L, n) for L in (0.0, 20.0) for n in (12, 24)]
    rjobs = [(arm, st, n, 31000 + 1000 * c + r) for c, (arm, st, n) in enumerate(cells) for r in range(k_rob)]
    RD = pd.concat(ctx.map(robust, rjobs), ignore_index=True)
    ctx.table(RD, "e03_robust")
    RR = robust_rates(RD)
    ctx.table(RR, "e03_robust_rates")
    plot_robust(ctx, RR)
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
                               SRR[SRR.scenario == "null"].groupby(["n_sessions", "rho"])["rho_hat"].mean().items()},
            "robust": {f"{r.arm}|{r.setting}|n{int(r.n_sessions)}|{r.group}": C.r4(r.rate) for r in RR.itertuples()},
            "robust_studies_per_cell": int(RR["n_studies"].max())}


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
