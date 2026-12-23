"""karun on a public dense-sampling dataset: LifeSnaps (Yfantidou et al., 2022).

71 people, a Fitbit Sense smartwatch and daily ecological momentary assessment
for about four months. Data: Zenodo 10.5281/zenodo.7229547 (CC BY 4.0); this
script reads ``csv_rais_anonymized/daily_fitbit_sema_df_unprocessed.csv``
from that archive and writes nothing back to it.

    python scripts/realdata/lifesnaps.py --csv <path to daily_fitbit_sema_df_unprocessed.csv> --out <folder>

Each calendar day is one session of that person. Fitbit dates a night's sleep
by the morning it ends, so sleep and mood on the same date mean last night's
sleep and today's mood. The script writes, to ``--out``:

* ``coverage.csv``: people, days and days per person for every measure;
* ``gate.csv``: what the design gate allows for this design and why;
* ``icc_curve.csv``: ICC of a k-day average, k = 1..14, per measure, among
  people with at least 28 days of that measure;
* ``coupling.csv``: within- and between-person coupling of each mood with
  sleep, HRV, resting heart rate and steps (x standardised, so beta is the
  change in the probability of reporting the mood per SD of x), with
  independent and CAR(1) residuals;
* ``lagged.csv``: last night's sleep and tiredness at lags -3..3 days;
* ``logistic.csv``: the same within/between coupling as a logistic GEE
  (person clusters, exchangeable working correlation), because the moods are
  binary; with the average marginal effect of the within-person term and the
  contextual (between minus within) effect and its p value;
* ``min_reports.csv``: the CAR(1) coupling of the four within-person
  associations that survived correction, among people with at least 20 mood
  reports;
* ``missingness.csv`` / ``missingness_joint.csv``: does a day's mood report
  go missing more often after a short night, on a low-step day, or after a
  tired report (person-fixed-effects logistic regression, karun's
  missingness diagnostic)?
* ``lifesnaps.pdf``/``.png``: the figure.
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import karun as kr
from karun.viz import style

#: Fitbit day-level measures (LifeSnaps column -> karun measure name).
FITBIT = {"resting_hr": "RestingHR", "rmssd": "HRV_RMSSD", "nightly_temperature": "SkinTemp",
          "minutesAsleep": "SleepMinutes", "sleep_efficiency": "SleepEfficiency", "steps": "Steps",
          "very_active_minutes": "VeryActiveMinutes", "sedentary_minutes": "SedentaryMinutes",
          "stress_score": "StressScore"}
#: Daily EMA: whether the mood was reported that day (0/1).
EMA = {"HAPPY": "happy", "TENSE/ANXIOUS": "tense", "TIRED": "tired", "RESTED/RELAXED": "rested",
       "SAD": "sad", "ALERT": "alert"}

#: Reliability: measures, the days a person needs to enter, the longest average.
ICC_MEASURES = ["wristband:RestingHR", "wristband:HRV_RMSSD", "wristband:SkinTemp", "wristband:Steps",
                "wristband:SleepMinutes", "ema:tired", "ema:tense", "ema:happy"]
MIN_DAYS, MAX_K = 28, 14
#: Coupling: moods (y) and day-level physiology (x).
MOODS = ["ema:tense", "ema:tired", "ema:rested", "ema:happy"]
DRIVERS = ["wristband:SleepMinutes", "wristband:HRV_RMSSD", "wristband:RestingHR", "wristband:Steps"]


def build_study(csv: Path) -> kr.Study:
    d = pd.read_csv(csv)
    d["subject"] = d["id"].astype(str)
    d["start"] = pd.to_datetime(d["date"])
    d["session"] = d["start"].dt.strftime("%Y-%m-%d")
    d = d.drop_duplicates(["subject", "session"])
    long = []
    for src, (mod, table) in {**{k: ("wristband", v) for k, v in FITBIT.items()},
                             **{k: ("ema", v) for k, v in EMA.items()}}.items():
        v = pd.to_numeric(d[src], errors="coerce")
        long.append(pd.DataFrame({"subject": d["subject"], "session": d["session"], "task": "all",
                                  "modality": mod, "measure": table, "value": v}).dropna(subset=["value"]))
    feats = pd.concat(long, ignore_index=True)
    sessions = d[["subject", "session", "start"]].assign(task="all")
    return kr.Study(sessions=sessions, features=feats)


def restrict(study: kr.Study, feature: str, min_days: int) -> kr.Study:
    """Only ``feature``, and only people with at least ``min_days`` days of it."""
    mod, meas = feature.split(":")
    f = study.features
    f = f[(f["modality"] == mod) & (f["measure"] == meas)]
    n = f.groupby("subject")["session"].nunique()
    keep = n.index[n >= min_days]
    f = f[f["subject"].isin(keep)]
    s = study.sessions[study.sessions["subject"].isin(keep)]
    return kr.Study(sessions=s, features=f)


def days_needed(curve: pd.DataFrame, target: float = 0.8) -> tuple[float, bool]:
    """Fewest days with ICC >= target; else Spearman-Brown from the longest average (extrapolated)."""
    hit = curve.loc[curve["icc"] >= target, "k"]
    if len(hit):
        return float(hit.min()), False
    last = curve.sort_values("k").iloc[-1]
    k, r = float(last["k"]), float(last["icc"])
    if r <= 0:
        return float("inf"), True
    r1 = r / (k - (k - 1) * r)
    return float(np.ceil(target * (1 - r1) / ((1 - target) * r1))), True


def reliability(study: kr.Study) -> pd.DataFrame:
    rows = []
    for feat in ICC_MEASURES:
        sub = restrict(study, feat, MIN_DAYS)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            c = kr.longitudinal.icc_curve(sub, [feat], common_only=False, max_sessions=MAX_K, rng=0)
        c = c.assign(feature=feat, people=sub.features["subject"].nunique())
        need, extrap = days_needed(c)
        rows.append(c.assign(days_for_0_8=need, extrapolated=extrap))
    return pd.concat(rows, ignore_index=True)


def standardise(study: kr.Study, features: list[str]) -> kr.Study:
    """z-score the given features across all person-days (the moods stay 0/1)."""
    f = study.features.copy()
    key = f["modality"] + ":" + f["measure"]
    for feat in features:
        m = key == feat
        v = f.loc[m, "value"]
        f.loc[m, "value"] = (v - v.mean()) / v.std()
    return kr.Study(sessions=study.sessions, features=f)


def couple(study: kr.Study) -> pd.DataFrame:
    z = standardise(study, DRIVERS)
    out = []
    for res in ("iid", "car1"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            t = kr.coupling.coupling(z, MOODS, DRIVERS, covariates=["order"], residual=res, time="start").table
        out.append(t)
    return pd.concat(out, ignore_index=True)


def day_table(study: kr.Study) -> pd.DataFrame:
    """One row per person-day: day index and every feature as a column."""
    f = study.features.assign(name=study.features["modality"] + ":" + study.features["measure"])
    W = f.pivot_table(index=["subject", "session"], columns="name", values="value", aggfunc="mean").reset_index()
    S = study.sessions[["subject", "session", "start"]].drop_duplicates(["subject", "session"])
    W = S.merge(W, on=["subject", "session"], how="left").sort_values(["subject", "start"], ignore_index=True)
    W["day"] = (W["start"] - W.groupby("subject")["start"].transform("min")).dt.days.astype(float)
    return W


def logistic(study: kr.Study) -> pd.DataFrame:
    """Logistic GEE: within/between coupling (and the contextual effect) for every mood x driver pair."""
    import statsmodels.api as sm
    W = day_table(study)
    rows = []
    for y in MOODS:
        for x in DRIVERS:
            d = W[["subject", "day", y, x]].dropna().copy()
            d["z"] = (d[x] - d[x].mean()) / d[x].std()
            d["z_between"] = d.groupby("subject")["z"].transform("mean")
            d["z_within"] = d["z"] - d["z_between"]
            d["day_z"] = (d["day"] - d["day"].mean()) / d["day"].std()
            fam, cov = sm.families.Binomial(), sm.cov_struct.Exchangeable()
            wb = sm.GEE(d[y], sm.add_constant(d[["z_within", "z_between", "day_z"]]), groups=d["subject"],
                        family=fam, cov_struct=cov).fit()
            # Mundlak form: the person-mean coefficient is between minus within (the contextual effect)
            mk = sm.GEE(d[y], sm.add_constant(d[["z", "z_between", "day_z"]]), groups=d["subject"],
                        family=fam, cov_struct=sm.cov_struct.Exchangeable()).fit()
            pr = wb.fittedvalues if hasattr(wb, "fittedvalues") else wb.predict()
            ame = float(np.mean(pr * (1 - pr)) * wb.params["z_within"])
            rows.append(dict(y=y, x=x, log_odds_within=wb.params["z_within"], se_within=wb.bse["z_within"],
                             p_within=wb.pvalues["z_within"], ame_within=ame,
                             log_odds_between=wb.params["z_between"], p_between=wb.pvalues["z_between"],
                             contextual=mk.params["z_between"], p_contextual=mk.pvalues["z_between"],
                             n_subjects=d["subject"].nunique(), n_obs=len(d)))
    out = pd.DataFrame(rows)
    from wnirs.analysis import fdr_bh
    out["q_within"] = fdr_bh(out["p_within"].to_numpy())
    return out


SURVIVED = [("ema:tired", "wristband:SleepMinutes"), ("ema:rested", "wristband:SleepMinutes"),
            ("ema:happy", "wristband:Steps"), ("ema:tense", "wristband:Steps")]


def min_reports(study: kr.Study, minimum: int = 20) -> pd.DataFrame:
    """CAR(1) coupling of the surviving pairs among people with at least ``minimum`` mood reports."""
    f = study.features
    n = f[(f["modality"] == "ema") & (f["measure"] == "tired")].groupby("subject")["session"].nunique()
    keep = n.index[n >= minimum]
    sub = kr.Study(sessions=study.sessions[study.sessions["subject"].isin(keep)],
                   features=f[f["subject"].isin(keep)])
    z = standardise(sub, DRIVERS)
    out = []
    for y, x in SURVIVED:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out.append(kr.coupling.coupling(z, y, x, covariates=["order"], residual="car1", time="start").table)
    return pd.concat(out, ignore_index=True).assign(min_reports=minimum)


def missingness(study: kr.Study):
    """Is a missing mood report predicted by last night's sleep, the day's steps or the last report?"""
    W = day_table(study)
    occ = W[["subject", "day", "ema:tired", "wristband:SleepMinutes", "wristband:Steps"]].rename(
        columns={"day": "time", "ema:tired": "value"}).assign(measure="ema:tired")
    for c in ("wristband:SleepMinutes", "wristband:Steps"):
        g = occ.groupby("subject")[c]
        occ[c] = (occ[c] - g.transform("mean")) / g.transform("std")
    occ = occ.rename(columns={"wristband:SleepMinutes": "sleep", "wristband:Steps": "steps"})
    occ = occ.dropna(subset=["sleep", "steps"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return kr.missing.missingness_diagnostics(occ, treated=None, covariates=["sleep", "steps"])


DELTAS = (-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0)


def delta_adjusted(study: kr.Study, n_imp: int = 20, seed: int = 0) -> pd.DataFrame:
    """Tipping-point analysis on the log-odds scale for the surviving within-person associations.

    Days inside each person's reporting window (first to last mood report) with the predictor recorded but no
    report are imputed from the logistic GEE of the analysis (within, between, day), with coefficients drawn from
    their sampling distribution, after adding ``delta`` to the log-odds: delta > 0 means that people were more
    likely to have the mood on days they did not report than the observed data predict. Each completed data set is
    refitted and the within-person log-odds are pooled by Rubin's rules.
    """
    import statsmodels.api as sm
    from scipy import stats as st
    W = day_table(study)
    rng = np.random.default_rng(seed)
    rows = []
    for y, x in SURVIVED:
        d = W[["subject", "day", y, x]].dropna(subset=[x]).copy()
        seen = d.dropna(subset=[y]).groupby("subject")["day"].agg(["min", "max"])
        d = d.merge(seen, left_on="subject", right_index=True)
        d = d[(d["day"] >= d["min"]) & (d["day"] <= d["max"])].drop(columns=["min", "max"])
        d["z"] = (d[x] - d[x].mean()) / d[x].std()
        d["z_between"] = d.groupby("subject")["z"].transform("mean")
        d["z_within"] = d["z"] - d["z_between"]
        d["day_z"] = (d["day"] - d["day"].mean()) / d["day"].std()
        X = sm.add_constant(d[["z_within", "z_between", "day_z"]])
        obs = d[y].notna().to_numpy()
        fit = sm.GEE(d.loc[obs, y], X[obs], groups=d.loc[obs, "subject"], family=sm.families.Binomial(),
                     cov_struct=sm.cov_struct.Exchangeable()).fit()
        draws = rng.multivariate_normal(fit.params.to_numpy(), fit.cov_params().to_numpy(), n_imp)
        for delta in DELTAS:
            est, var = [], []
            for b in draws:
                yy = d[y].to_numpy().copy()
                eta = X[~obs].to_numpy() @ b + delta
                yy[~obs] = rng.random((~obs).sum()) < 1 / (1 + np.exp(-eta))
                f = sm.GEE(yy, X, groups=d["subject"], family=sm.families.Binomial(),
                           cov_struct=sm.cov_struct.Exchangeable()).fit()
                est.append(f.params["z_within"])
                var.append(f.bse["z_within"] ** 2)
            est, var = np.array(est), np.array(var)
            qbar, ubar, bvar = est.mean(), var.mean(), est.var(ddof=1)
            T = ubar + (1 + 1 / n_imp) * bvar
            dfr = (n_imp - 1) * (1 + ubar / ((1 + 1 / n_imp) * bvar)) ** 2
            p = 2 * st.t.sf(abs(qbar) / np.sqrt(T), dfr)
            rows.append(dict(y=y, x=x, delta=delta, log_odds_within=qbar, se=np.sqrt(T), p=p,
                             n_obs=int(obs.sum()), n_imputed=int((~obs).sum()), n_subjects=d["subject"].nunique(),
                             n_imp=n_imp))
    return pd.DataFrame(rows)


LABEL = {"wristband:RestingHR": "Resting HR", "wristband:HRV_RMSSD": "HRV (RMSSD)",
         "wristband:SkinTemp": "Skin temperature", "wristband:Steps": "Steps",
         "wristband:SleepMinutes": "Sleep minutes", "ema:tired": "Mood: tired", "ema:tense": "Mood: tense",
         "ema:happy": "Mood: happy", "ema:rested": "Mood: rested"}


def figure(icc: pd.DataFrame, cpl: pd.DataFrame, lag: pd.DataFrame, out: Path) -> None:
    style.use()
    fig, ax = style.figure(1, 3, height=2.6)
    # a: reliability against days averaged
    phys = [f for f in ICC_MEASURES if f.startswith("wristband")]
    for i, feat in enumerate(ICC_MEASURES):
        c = icc[icc["feature"] == feat].sort_values("k")
        col = style.SERIES[i] if feat in phys else style.INK_MUTED
        ls = "-" if feat in phys else "--"
        name = LABEL[feat] if feat in phys else ("Mood (tired, tense, happy)" if feat == "ema:tired" else None)
        ax[0].plot(c["k"], c["icc"], ls, color=col, lw=1.5, label=name)
    style.nominal(ax[0], 0.8)
    ax[0].set(xlabel="Days averaged", ylabel="ICC of the k-day average", ylim=(-0.1, 1.02), xlim=(1, MAX_K),
              xticks=[1, 7, 14])
    ax[0].legend(fontsize=6, loc="lower right", frameon=False, ncol=1)
    # b: within vs between, CAR(1) model
    t = cpl[cpl["residual"] == "car1"].reset_index(drop=True)
    ypos = np.arange(len(t))[::-1]
    for b, s, col, off, name in [("beta_within", "se_within", style.SERIES[0], 0.15, "Within person"),
                                                ("beta_between", "se_between", style.SERIES[1], -0.15, "Between people")]:
        ax[1].errorbar(t[b], ypos + off, xerr=1.96 * t[s], fmt="o", ms=3, color=col, lw=1, label=name)
    ax[1].axvline(0, color=style.INK_MUTED, lw=0.6)
    names = [f"{LABEL[y].split(': ')[1]} ~ {LABEL[x]}" + (" *" if q < 0.05 else "")
             for y, x, q in zip(t["y"], t["x"], t["q_within"])]
    ax[1].set_yticks(ypos, names, fontsize=6)
    ax[1].set(xlabel="Change in P(mood) per SD of x")
    ax[1].legend(fontsize=6, loc="lower center", bbox_to_anchor=(0.6, 1.0), ncol=2, frameon=False)
    # c: lagged coupling
    ax[2].bar(lag["lag"], lag["r"], color=[style.SERIES[0] if q < 0.05 else style.INK_MUTED for q in lag["q"]],
              width=0.6)
    ax[2].axhline(0, color=style.INK_MUTED, lw=0.6)
    ax[2].set(xlabel="Lag (days; 0 = the night before the report)", ylabel="Within-person r (sleep, tired)",
              xticks=lag["lag"])
    style.label_panels(ax)
    style.save(fig, "lifesnaps", out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    study = build_study(a.csv)
    print(study.summary())
    cover = study.features.groupby(["modality", "measure"]).agg(
        people=("subject", "nunique"), days=("session", "size"),
        median_days_per_person=("subject", lambda s: s.value_counts().median())).reset_index()
    cover.to_csv(a.out / "coverage.csv", index=False)
    print(cover.to_string(index=False))
    gate = kr.available_analyses(study)
    gate.to_csv(a.out / "gate.csv", index=False)
    print(gate[["analysis", "ok", "reason"]].to_string(index=False))

    icc = reliability(study)
    icc.to_csv(a.out / "icc_curve.csv", index=False)
    print(icc[icc["k"].isin([1, 7, 14])].pivot(index="feature", columns="k", values="icc").round(2).to_string())
    print(icc.groupby("feature")[["people", "days_for_0_8", "extrapolated"]].first().to_string())

    cpl = couple(study)
    cpl.to_csv(a.out / "coupling.csv", index=False)
    cols = ["y", "x", "residual", "beta_within", "se_within", "q_within", "beta_between", "p_between", "rho",
            "p_lrt_residual", "n_subjects", "n_obs"]
    print(cpl[cols].round(4).to_string(index=False))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lag = kr.coupling.lagged_coupling(study, "wristband:SleepMinutes", "ema:tired", max_lag=3, time="start")
    lag.to_csv(a.out / "lagged.csv", index=False)
    print(lag.round(4).to_string(index=False))
    figure(icc, cpl, lag, a.out)

    lg = logistic(study)
    lg.to_csv(a.out / "logistic.csv", index=False)
    print(lg.round(4).to_string(index=False))
    mr = min_reports(study)
    mr.to_csv(a.out / "min_reports.csv", index=False)
    print(mr[["y", "x", "beta_within", "se_within", "p_within", "n_subjects", "n_obs"]].round(4).to_string(index=False))
    md = missingness(study)
    md.pooled.to_csv(a.out / "missingness.csv", index=False)
    md.joint.to_csv(a.out / "missingness_joint.csv", index=False)
    print(md.pooled.round(4).to_string(index=False))
    print(md.joint.round(4).to_string(index=False))
    print(md.message)
    da = delta_adjusted(study)
    da.to_csv(a.out / "delta_adjusted.csv", index=False)
    print(da.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
