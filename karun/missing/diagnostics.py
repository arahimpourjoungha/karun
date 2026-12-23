"""Who is missing, when, and in which state: diagnostics of the missingness mechanism.

Missing observations in a dense-sampled study are rarely an accident of the
clock. EMA prompts go unanswered when people are busy or stressed, sessions
are skipped in bad weeks, and a wristband comes off during exercise. Three
mechanisms (Rubin 1976, Biometrika 63:581-592) decide what an analysis of
the observed values can be trusted to say:

MCAR  missing completely at random: missingness depends on nothing; the
      observed values are a random subset and any analysis is unbiased.
MAR   missing at random: missingness depends only on things that are
      observed (time, phase, the previous answer); a likelihood analysis or
      a multiple imputation that conditions on them is unbiased.
MNAR  missing not at random: missingness depends on the unobserved value
      itself (a prompt skipped *because* the person is stressed right now);
      no analysis of the observed data alone is unbiased, and only a
      sensitivity analysis (:mod:`.sensitivity`) can say how much it matters.

:func:`missingness_diagnostics` regresses the missing indicator of every
scheduled occasion on time, phase and the person's **previous observed
value** of the same measure (plus any fully observed covariates), within
person. Any dependence rejects MCAR. Dependence on the previous value is the
observable trace of a state-driven mechanism: when the measured state is
autocorrelated, a person who skips prompts while stressed has, on average, a
higher last-observed stress before a skipped prompt. The diagnostic cannot
tell MAR from MNAR -- no test on observed data can (Molenberghs et al. 2008,
J R Stat Soc B 70:371-388) -- but it says which way to look, and the delta
of a sensitivity analysis should be chosen with it in mind.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from ..core import Study
from ..design.shape import session_table
from ..longitudinal.data import resolve_features

OCCASION_COLUMNS = ["subject", "time", "measure", "value"]


def session_occasions(study: Study, measures: str | Sequence[str], *, task: str | None = None,
                      treatment: str | Sequence[str] = "treatment") -> pd.DataFrame:
    """Every scheduled session x measure, observed or not.

    A session that is in the sessions table but has no finite value of a
    measure is a missing occasion. Returns subject, session, time (session
    order), phase, treated, measure (``modality:measure``), value (NaN when
    missing).
    """
    labels = resolve_features(study, measures)
    trt = (treatment,) if isinstance(treatment, str) else tuple(treatment)
    S = session_table(study)[["subject", "session", "order", "phase"]].rename(columns={"order": "time"})
    f = study.features.assign(measure=study.features["modality"] + ":" + study.features["measure"])
    f = f[f["measure"].isin(labels) & np.isfinite(f["value"])]
    if task is not None:
        f = f[(f["task"] == task) | (f["task"] == "all")]
    v = f.groupby(["subject", "session", "measure"], as_index=False)["value"].mean()
    grid = S.merge(pd.DataFrame({"measure": labels}), how="cross")
    out = grid.merge(v, on=["subject", "session", "measure"], how="left")
    out["treated"] = out["phase"].astype(str).isin(trt)
    return out.sort_values(["measure", "subject", "time"], kind="stable", ignore_index=True)


def prompt_occasions(prompts: pd.DataFrame, items: str | Sequence[str], *, time: str = "prompt") -> pd.DataFrame:
    """A prompt table (one row per scheduled prompt, items NaN when unanswered) in long occasion form.

    Real EMA exports usually hold only answered prompts; the schedule has to
    come from the study protocol or the platform's notification log, since a
    prompt that was never logged cannot be counted as missed.
    """
    items = [items] if isinstance(items, str) else list(items)
    P = prompts[["subject", time, *items]].rename(columns={time: "time"})
    L = P.melt(id_vars=["subject", "time"], value_vars=items, var_name="measure", value_name="value")
    L["subject"] = L["subject"].astype(str)
    return L.sort_values(["measure", "subject", "time"], kind="stable", ignore_index=True)


def attach_phase(occasions: pd.DataFrame, study: Study, *, treatment: str | Sequence[str] = "treatment",
                 time: str = "time") -> pd.DataFrame:
    """Phase and treated flag of timestamped occasions, from the session schedule.

    Each occasion takes the phase of the latest session that started at or
    before it; occasions before a person's first session take the first
    session's phase (a lead-in belongs to baseline).
    """
    trt = (treatment,) if isinstance(treatment, str) else tuple(treatment)
    S = (study.sessions.drop_duplicates(["subject", "session"])[["subject", "start", "phase"]]
         .dropna(subset=["start"]).sort_values("start"))
    O = occasions.copy()
    O["_t"] = pd.to_datetime(O[time])
    O = O.sort_values("_t")
    M = pd.merge_asof(O, S.rename(columns={"start": "_t"}), on="_t", by="subject", direction="backward")
    first = S.groupby("subject")["phase"].first()
    M["phase"] = M["phase"].fillna(M["subject"].map(first))
    M["treated"] = M["phase"].astype(str).isin(trt)
    return M.drop(columns="_t").sort_values(["measure", "subject", time], kind="stable", ignore_index=True)


def compliance_summary(occasions: pd.DataFrame, *, by: Sequence[str] = ("subject",)) -> pd.DataFrame:
    """Scheduled, observed and missing occasions per group, with the longest run of misses.

    ``by`` adds grouping columns to measure (e.g. ``("subject", "phase")``).
    Long runs matter beyond the rate: a 10 % miss rate spread evenly is
    harmless for a lagged analysis, a 10 % rate in one block is a gap that
    breaks it.
    """
    keys = ["measure", *by]
    rows = []
    for k, q in occasions.sort_values(["subject", "time"], kind="stable").groupby(keys, sort=True):
        miss = q["value"].isna().to_numpy()
        rows.append(dict(zip(keys, k if isinstance(k, tuple) else (k,))) | dict(
            scheduled=miss.size, observed=int((~miss).sum()), missing=int(miss.sum()),
            rate=float((~miss).mean()), longest_missing_run=_longest_run(miss)))
    return pd.DataFrame(rows)


def _longest_run(m: np.ndarray) -> int:
    best = run = 0
    for x in m:
        run = run + 1 if x else 0
        best = max(best, run)
    return best


@dataclass
class MissingnessDiagnostic:
    """Result of :func:`missingness_diagnostics`.

    Attributes
    ----------
    pooled : DataFrame
        measure, term, log_odds (change in log-odds of *missing* per unit of
        the predictor), se, t, df, p, odds_ratio, n_subjects, n_occasions.
    joint : DataFrame
        measure, F, df1, df2, p: the joint test that missingness depends on
        none of the predictors (a within-person test of MCAR).
    per_person : DataFrame
        measure, subject, term, log_odds, se, p, n_missing, n_observed (NaN
        coefficients where a person has too few misses or separation).
    compliance : DataFrame
        :func:`compliance_summary` per measure and subject.
    message : str
    """
    pooled: pd.DataFrame
    joint: pd.DataFrame
    per_person: pd.DataFrame
    compliance: pd.DataFrame
    message: str

    def mcar_rejected(self, alpha: float = 0.05) -> pd.Series:
        """Measure -> whether the joint test rejects MCAR at ``alpha``."""
        return self.joint.set_index("measure")["p"] < alpha


def _predictors(q: pd.DataFrame, treated: str | None, covariates: Sequence[str], lag_value: bool) -> pd.DataFrame:
    """Within-person predictors of one measure's occasions (rows aligned with ``q``)."""
    g = q.groupby("subject", sort=False)
    P = pd.DataFrame(index=q.index)
    t = q["time"]
    if np.issubdtype(t.dtype, np.datetime64):
        t = (t - t.min()).dt.total_seconds() / 86400.0
    lo, rng = t.groupby(q["subject"]).transform("min"), t.groupby(q["subject"]).transform(np.ptp)
    P["time"] = (t - lo) / rng.where(rng > 0)
    if treated is not None:
        P["treated"] = q[treated].astype(float)
    if lag_value:
        prev = g["value"].transform(lambda v: v.ffill().shift(1))
        m = prev.groupby(q["subject"]).transform("mean")
        s = prev.groupby(q["subject"]).transform("std")
        P["previous_value"] = (prev - m) / s.where(s > 0)
    for c in covariates:
        x = q[c].astype(float)
        m = x.groupby(q["subject"]).transform("mean")
        s = x.groupby(q["subject"]).transform("std")
        P[c] = (x - m) / s.where(s > 0)
    return P


def missingness_diagnostics(occasions: pd.DataFrame, *, treated: str | None = "treated",
                            covariates: Sequence[str] = (), lag_value: bool = True, min_events: int = 5,
                            alpha: float = 0.05) -> MissingnessDiagnostic:
    """Does missingness depend on time, phase or the person's recent state? Per measure.

    Fits, for each measure, a logistic regression of the missing indicator on

    time            the occasion's position in the person's series, scaled to
                    0..1 (log-odds change from first to last occasion)
    treated         the phase indicator (when the column exists)
    previous_value  the person's last observed value of the measure before
                    this occasion, standardised within person (per SD)
    covariates      fully observed occasion-level columns, standardised
                    within person

    with one intercept per person (so a person who simply answers less often
    does not register as a predictor effect; people who never or always miss
    carry no within-person information and drop out, as in conditional
    logistic regression) and a leave-one-person-out jackknife covariance,
    tested on ``G - 1`` df (the joint test on ``F(k, G - k)``), because
    sandwich standard errors are anti-conservative with few people. The joint F test of all predictors is a within-person
    test of MCAR. Per-person logistic regressions are reported alongside, for
    people with at least ``min_events`` missing and observed occasions.

    Read the joint test first: at 12 people under MCAR it rejects at close
    to the nominal rate (E15), while the single-term t tests are liberal
    (about twice nominal), so a lone term at p just under .05 is weak evidence.

    What it can conclude: a significant ``previous_value`` (or covariate)
    effect means the observed values are not a random sample of the
    person's occasions, so the person's observed mean is biased unless the
    analysis conditions on that variable. What it cannot: tell whether, given
    the previous value, missingness still depends on the current unobserved
    one (MNAR). With few occasions per person the fixed person intercepts
    bias the coefficients away from zero (incidental-parameter bias); the
    test stays valid, the size is approximate.

    Parameters
    ----------
    occasions : DataFrame
        One row per scheduled occasion: subject, time (numeric or datetime),
        measure, value (NaN when missing), plus ``treated`` and covariates.
        From :func:`session_occasions`, :func:`prompt_occasions` (with
        :func:`attach_phase`) or any equivalent table.
    """
    need = ["subject", "time", "measure", "value"]
    missing_cols = [c for c in need if c not in occasions]
    if missing_cols:
        raise ValueError(f"occasions needs column(s) {missing_cols}.")
    use_treated = treated if treated is not None and treated in occasions else None
    pooled, joint, person = [], [], []
    for meas, q in occasions.groupby("measure", sort=True):
        q = q.sort_values(["subject", "time"], kind="stable").reset_index(drop=True)
        P = _predictors(q, use_treated, covariates, lag_value)
        y = q["value"].isna().astype(float)
        ok = np.all(np.isfinite(P.to_numpy(float)), axis=1)
        vary = y.groupby(q["subject"]).transform(lambda v: 0 < v.mean() < 1).astype(bool)
        sel = ok & vary.to_numpy()
        terms = [c for c in P if P.loc[sel, c].std() > 0]
        res = _pooled_logit(y[sel], P.loc[sel, terms], q.loc[sel, "subject"])
        if res is not None:
            tab, F = res
            pooled.append(tab.assign(measure=meas))
            joint.append(dict(measure=meas) | F)
        for sb, idx in q.loc[ok].groupby("subject").groups.items():
            person.extend(dict(measure=meas, subject=sb) | r
                          for r in _person_logit(y[idx], P.loc[idx, terms], min_events))
    if not pooled:
        raise ValueError("No measure has people with both missing and observed occasions.")
    pooled = pd.concat(pooled, ignore_index=True)
    pooled = pooled[["measure", *[c for c in pooled if c != "measure"]]]
    joint = pd.DataFrame(joint)
    rej = joint.loc[joint["p"] < alpha, "measure"].tolist()
    msg = (f"Missingness depends on time, phase or the previous value for {rej} (joint p < {alpha}): not MCAR. "
           f"Condition the analysis (or the imputation model) on the predictors that matter, and run a "
           f"delta-adjusted sensitivity analysis for the possibility that it depends on the unobserved value "
           f"itself." if rej else
           f"No measure's missingness depends detectably on time, phase or the previous value (joint p >= "
           f"{alpha}). This does not establish MCAR or rule out MNAR; it is consistent with them.")
    comp = compliance_summary(occasions, by=("subject",))
    return MissingnessDiagnostic(pooled, joint, pd.DataFrame(person), comp, msg)


def _pooled_logit(y: pd.Series, P: pd.DataFrame, subject: pd.Series) -> tuple[pd.DataFrame, dict] | None:
    """Fixed-person-intercept logistic regression with a leave-one-person-out (jackknife) covariance.

    Cluster-robust sandwich standard errors are too small with the dozen or
    so people a precision study has (the joint test rejects about three
    times too often at 12 people under MCAR); the jackknife over people
    (Efron & Stein 1981; the CR3 estimator of MacKinnon & White 1985) is
    conservative instead. The joint statistic is referred to F(k, G - k),
    Hotelling's small-sample scaling.
    """
    subj = subject.astype(str).to_numpy()
    people = np.unique(subj)
    G, k = people.size, P.shape[1]
    if G < k + 2 or not k:
        return None
    Xp = P.to_numpy(float)
    D = (subj[:, None] == people[None, :]).astype(float)
    yv = y.to_numpy(float)
    full = _logit_fe(yv, Xp, D, all_params=True)
    b, a = full[:k], full[k:]
    # warm start from the full fit, person intercepts included: starting the
    # intercepts at zero next to large slopes can make IRLS diverge
    jack = np.array([_logit_fe(yv[subj != g], Xp[subj != g], D[subj != g][:, people != g],
                               start=np.concatenate([b, a[people != g]]))
                     for g in people])
    dev = jack - jack.mean(axis=0)
    V = (G - 1) / G * dev.T @ dev
    se = np.sqrt(np.diag(V))
    df = G - 1
    with np.errstate(divide="ignore", invalid="ignore"):
        t = b / se
    tab = pd.DataFrame({"term": list(P.columns), "log_odds": b, "se": se, "t": t, "df": float(df),
                        "p": 2 * stats.t.sf(np.abs(t), df), "odds_ratio": np.exp(b), "n_subjects": G,
                        "n_occasions": len(y)})
    W = float(b @ np.linalg.pinv(V) @ b)
    F = W * (G - k) / (k * (G - 1))
    return tab, dict(F=F, df1=k, df2=G - k, p=float(stats.f.sf(F, k, G - k)), n_subjects=G)


def _logit_fe(y: np.ndarray, X: np.ndarray, D: np.ndarray, start: np.ndarray | None = None,
              all_params: bool = False) -> np.ndarray:
    """Coefficients of a logistic regression with one intercept per person.

    Returns the predictor coefficients, or with ``all_params`` the person
    intercepts after them. ``start``, if given, holds both.
    """
    A = np.column_stack([X, D])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sm.GLM(y, A, family=sm.families.Binomial()).fit(start_params=start)
    params = np.asarray(fit.params)
    return params if all_params else params[:X.shape[1]]


def _person_logit(y: pd.Series, P: pd.DataFrame, min_events: int) -> list[dict]:
    n_miss, n_obs = int(y.sum()), int((1 - y).sum())
    base = dict(n_missing=n_miss, n_observed=n_obs)
    empty = [base | dict(term=c, log_odds=np.nan, se=np.nan, p=np.nan) for c in P]
    if min(n_miss, n_obs) < min_events or not P.shape[1]:
        return empty
    X = sm.add_constant(P.to_numpy(float), has_constant="add")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = sm.Logit(y.to_numpy(), X).fit(disp=0, maxiter=100)
    except (np.linalg.LinAlgError, ValueError, sm.tools.sm_exceptions.PerfectSeparationError):
        return empty
    b, se, p = np.asarray(fit.params)[1:], np.asarray(fit.bse)[1:], np.asarray(fit.pvalues)[1:]
    if not fit.mle_retvals.get("converged", True) or np.any(np.abs(b) > 15):
        return empty
    return [base | dict(term=c, log_odds=b[i], se=se[i], p=p[i]) for i, c in enumerate(P)]
