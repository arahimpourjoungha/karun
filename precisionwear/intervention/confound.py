"""Treatment versus time: diagnosing and, where possible, separating the two.

A within-person phase comparison estimates

    treatment effect + (drift between the average baseline and the average
    treatment session)

and the second term is only zero by assumption. How much a design can say
about the first term depends on how phase and time are arranged:

blocked, simultaneous   every subject switches once, at the same point in
                        time. Phase is a function of time; nothing in the data
                        separates them. A model with a time covariate still
                        returns a number, but only because it assumes the
                        drift has a particular shape (linear, say) that a step
                        does not have.
staggered               subjects switch at different times (a multiple-baseline
                        design). At a given time some people are treated and
                        some are not, so a time effect shared across people can
                        be estimated without assuming its shape, and the
                        treatment effect is the departure from it at the switch.
interleaved             phases alternate within a person (ABAB, N-of-1 cross-
                        over). Time and treatment are separated within each
                        person.

:func:`design_diagnostic` says which of these a study is and warns when phase
and time are confounded; :func:`order_adjusted_effects` and
:func:`within_phase_trends` are the single-person checks;
:func:`multilevel_phase_effect` is the multi-person model that uses staggering.

Serial correlation. Both models take ``residual="ar1"``/``"car1"``
(:mod:`precisionwear.longitudinal.mixed_ar`). A phase indicator in a
two-block design is the slowest-varying predictor possible, and residuals
that carry over between sessions make the independent-residual standard
error of its effect too small (Ma, Mermelstein & Hedeker 2020); the
continuous-time AR(1) on ``time`` lets that carry-over decay with the gap
between sessions.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np
import pandas as pd

from statsmodels.regression.mixed_linear_model import MixedLM
from wnirs.analysis import fdr_bh, fit_mixed
from wnirs.analysis.mixed import random_intercept, random_slope

from ..core import Study
from ..longitudinal.mixed_ar import Residual, check_residual, fit_mixed_ar, lr_test
from ._common import (FEATURE, Labels, TimeAxis, TimeConfoundWarning, UnidentifiedEffectError, feature_table, ols,
                      session_arms, t_two_sided)


@dataclass
class DesignDiagnostic:
    """How phase and time are arranged in a study.

    Attributes
    ----------
    per_subject : DataFrame
        subject, n_baseline, n_treatment, r_phase_time (correlation of the
        treatment indicator with time), vif_linear (factor by which adjusting
        for a linear time trend inflates the phase-effect variance,
        ``1 / (1 - r^2)``), n_switches (changes of arm in time order),
        blocked (exactly one switch, baseline first) and switch_time (time of
        the first treatment session).
    pooled_r : float
        Correlation of treatment with time after removing each subject's mean
        of both: how much of the phase contrast the pooled data share with time.
    interleaved : bool
        Some subject alternates between arms.
    staggered : bool
        At least two subjects switch at different times.
    confounded : bool
        Neither: phase cannot be separated from time without assuming the
        shape of the drift.
    message : str
    """
    per_subject: pd.DataFrame
    pooled_r: float
    interleaved: bool
    staggered: bool
    confounded: bool
    message: str


def design_diagnostic(study: Study, *, baseline: Labels = "baseline", treatment: Labels = "treatment",
                      time: TimeAxis = "order", warn: bool = True) -> DesignDiagnostic:
    """Quantify the phase-time confound and say which analyses can separate them.

    Reads only the sessions table, so it can be run before any data are
    collected, on the planned schedule. A :class:`TimeConfoundWarning` is
    issued when ``confounded`` is true and ``warn`` is set.
    """
    S = session_arms(study, baseline, treatment, time=time)
    rows = []
    for sb, q in S.groupby("subject", sort=True):
        x, t = q["treated"].to_numpy(float), q["time"].to_numpy(float)
        both = 0 < x.sum() < x.size
        r = float(np.corrcoef(x, t)[0, 1]) if both and np.ptp(t) > 0 else np.nan
        switches = int(np.sum(np.diff(x) != 0))
        rows.append(dict(subject=sb, n_baseline=int((x == 0).sum()), n_treatment=int(x.sum()),
                         r_phase_time=r, vif_linear=1 / (1 - r**2) if abs(r) < 1 else np.inf,
                         n_switches=switches, blocked=both and switches == 1 and x[0] == 0,
                         switch_time=t[x == 1].min() if both else np.nan))
    P = pd.DataFrame(rows)
    with_both = P[P["n_baseline"].gt(0) & P["n_treatment"].gt(0)]
    interleaved = bool((with_both["n_switches"] > 1).any())
    staggered = bool(with_both["switch_time"].nunique() >= 2)
    # Untreated people observed while others are treated (a concurrent control
    # arm) give the time course directly, whatever the switching pattern.
    first_switch = with_both["switch_time"].min()
    untreated = P["n_treatment"].eq(0) & P["n_baseline"].ge(2)
    late = S.groupby("subject")["time"].max()
    controls = bool(np.isfinite(first_switch)
                    and late.reindex(P.loc[untreated, "subject"]).ge(first_switch).any())
    confounded = not (interleaved or staggered or controls)

    xc = S["treated"].astype(float) - S.groupby("subject")["treated"].transform("mean")
    tc = S["time"] - S.groupby("subject")["time"].transform("mean")
    pooled_r = float(np.corrcoef(xc, tc)[0, 1]) if xc.std() > 0 and tc.std() > 0 else np.nan

    if interleaved:
        msg = ("Phases alternate within at least one person, so time and treatment are separated within "
               "person for those subjects.")
    elif controls:
        msg = ("Untreated people are observed while others are treated (a concurrent control arm), so the "
               "time course is estimated from the controls and separated from treatment by "
               "multilevel_phase_effect.")
    elif staggered:
        msg = ("Subjects switch at different times (staggered baselines): a time effect shared across "
               "people can be separated from treatment by multilevel_phase_effect. Within any one person "
               "the phases are still consecutive blocks.")
    else:
        msg = (f"Every treatment session follows every baseline session and all subjects switch at the same "
               f"time (pooled r(phase, time) = {pooled_r:.2f}). A phase difference here is indistinguishable "
               f"from drift over the study. order_adjusted_effects separates them only under an assumed "
               f"drift shape; within_phase_trends shows whether the baseline was already moving.")
    if confounded and warn:
        warnings.warn(msg, TimeConfoundWarning, stacklevel=2)
    return DesignDiagnostic(P, pooled_r, interleaved, staggered, confounded, msg)


def _poly(t: np.ndarray, degree: int) -> np.ndarray:
    z = (t - t.mean()) / (t.std() if t.std() > 0 else 1.0)
    return np.column_stack([z**k for k in range(1, degree + 1)])


def order_adjusted_effects(study: Study, *, baseline: Labels = "baseline", treatment: Labels = "treatment",
                           modalities: Sequence[str] | None = None, measures: Sequence[str] | None = None,
                           tasks: Sequence[str] | None = None, degree: int = 1, min_sessions: int = 3,
                           time: TimeAxis = "order", residual: Residual = "iid") -> pd.DataFrame:
    """Phase effect per person and feature with a polynomial in time as covariate.

    Fits ``value ~ 1 + treated + time + ... + time^degree`` by least squares
    within each subject x feature. The phase coefficient is the step at the
    switch over and above a smooth trend through both phases.

    What it can conclude: whether the data contain a step at the switch that
    a polynomial drift of this degree does not explain. What it cannot: rule
    out drift of any other shape. With the phases as two blocks a step is
    itself one possible shape of drift, so the adjusted effect rests entirely
    on the assumed form, and ``vif`` (how much the trend inflates the
    phase-effect variance) shows how weakly it is identified. Raising
    ``degree`` makes the model more agnostic and the estimate less precise;
    with blocked phases a high enough degree absorbs any step.

    ``residual="ar1"``/``"car1"`` fits the same model by generalised least
    squares with serially correlated errors on ``time`` (REML), still on
    ``n - p`` df. With a few dozen sessions the autocorrelation is estimated
    with a downward bias, so this narrows but does not close the gap to
    nominal error rates when residuals carry over.

    Returns
    -------
    DataFrame
        subject, modality, task, measure, n, difference (unadjusted), estimate,
        se, t, df, p (two-sided), q (BH across features within subject), vif,
        residual, rho (estimated autocorrelation; 0 for 'iid').
    """
    check_residual(residual)
    F = feature_table(study, baseline, treatment, modalities=modalities, measures=measures, tasks=tasks,
                      time=time)
    rows = []
    for key, q in F.groupby(["subject", *FEATURE], sort=True):
        x = q["treated"].to_numpy(float)
        y, t = q["value"].to_numpy(float), q["time"].to_numpy(float)
        if min(x.sum(), (1 - x).sum()) < min_sessions or x.size < degree + 3:
            continue
        T = np.column_stack([np.ones_like(t), _poly(t, degree)])
        XT = np.column_stack([T[:, :1], x, T[:, 1:]])
        rho = 0.0
        if residual == "iid":
            beta, se, df = ols(XT, y)
        else:
            f = fit_mixed_ar(y, XT, np.zeros(y.size), time=t, residual=residual)
            beta, se, df, rho = f.beta, f.se, y.size - XT.shape[1], f.rho
        fx = T @ np.linalg.lstsq(T, x, rcond=None)[0]
        r2 = 1 - np.sum((x - fx) ** 2) / np.sum((x - x.mean()) ** 2)
        rows.append(dict(zip(["subject", *FEATURE], key)) | dict(
            n=x.size, difference=y[x == 1].mean() - y[x == 0].mean(), estimate=beta[1], se=se[1],
            t=beta[1] / se[1], df=df, p=float(t_two_sided(beta[1] / se[1], df)),
            vif=1 / max(1 - r2, 1e-12), residual=residual, rho=rho))
    if not rows:
        raise ValueError(f"No subject x feature has {min_sessions}+ sessions in both arms.")
    out = pd.DataFrame(rows)
    out["q"] = out.groupby("subject")["p"].transform(lambda p: fdr_bh(p.to_numpy()))
    return out


def within_phase_trends(study: Study, *, baseline: Labels = "baseline", treatment: Labels = "treatment",
                        modalities: Sequence[str] | None = None, measures: Sequence[str] | None = None,
                        tasks: Sequence[str] | None = None, min_sessions: int = 4,
                        time: TimeAxis = "order") -> pd.DataFrame:
    """Linear slope over time inside each arm, per person and feature.

    A baseline that is already moving is the clearest sign that a phase
    difference contains drift: if the baseline slope extrapolated to the
    treatment sessions predicts most of the phase difference, the "effect"
    may be the trend continuing. A treatment-phase slope has three readings
    the data cannot separate on their own: a gradually building effect,
    tolerance, or the same drift.

    What it can conclude: whether each phase is stable over its own sessions.
    What it cannot: a flat baseline does not prove the absence of drift
    (short phases have little power for slopes), and a sloped one does not
    prove the phase effect is spurious.

    Returns
    -------
    DataFrame
        subject, modality, task, measure, arm ('baseline'/'treatment'), n,
        slope (per unit of ``time``), se, t, p, q (BH across features within
        subject and arm), and for the baseline arm ``extrapolated_difference``:
        the treatment-minus-baseline difference that the baseline trend alone
        predicts at the treatment sessions' mean time.
    """
    F = feature_table(study, baseline, treatment, modalities=modalities, measures=measures, tasks=tasks,
                      time=time)
    rows = []
    for key, q in F.groupby(["subject", *FEATURE], sort=True):
        t_trt = q.loc[q["treated"], "time"].to_numpy(float)
        for arm, sel in (("baseline", ~q["treated"]), ("treatment", q["treated"])):
            y, t = q.loc[sel, "value"].to_numpy(float), q.loc[sel, "time"].to_numpy(float)
            if y.size < min_sessions or np.ptp(t) == 0:
                continue
            beta, se, df = ols(np.column_stack([np.ones_like(t), t - t.mean()]), y)
            extra = beta[1] * (t_trt.mean() - t.mean()) if arm == "baseline" and t_trt.size else np.nan
            rows.append(dict(zip(["subject", *FEATURE], key)) | dict(
                arm=arm, n=y.size, slope=beta[1], se=se[1], t=beta[1] / se[1],
                p=float(t_two_sided(beta[1] / se[1], df)), extrapolated_difference=extra))
    if not rows:
        raise ValueError(f"No phase has {min_sessions}+ sessions with distinct times.")
    out = pd.DataFrame(rows)
    out["q"] = out.groupby(["subject", "arm"])["p"].transform(lambda p: fdr_bh(p.to_numpy()))
    return out


def _time_terms(t: np.ndarray, model: str, periods: int | None) -> np.ndarray:
    if model == "linear":
        return _poly(t, 1)
    codes = (pd.cut(t, periods, labels=False) if periods else pd.factorize(t, sort=True)[0])
    levels = np.unique(codes)
    return (codes[:, None] == levels[None, 1:]).astype(float)


def _fit_phase(y: np.ndarray, X: np.ndarray, subject: np.ndarray, slope: np.ndarray | None, t: np.ndarray,
               residual: str) -> dict:
    """REML fit of the treatment coefficient (column 1 of ``X``).

    :func:`wnirs.analysis.fit_mixed` is used first. Its unbounded optimiser
    can step to relative variances so large that the fixed-effect Cholesky
    factor breaks down (the subject effects span the intercept and the time
    terms); statsmodels' MixedLM then fits the same model, and ``engine``
    records which one did. Inference uses n - p residual df either way.
    With a serially correlated residual the model is fitted by
    :func:`~precisionwear.longitudinal.mixed_ar.fit_mixed_ar` instead.
    """
    df = X.shape[0] - X.shape[1]
    if residual != "iid":
        Z = np.column_stack([np.ones_like(y), slope]) if slope is not None else np.ones((y.size, 1))
        fit = fit_mixed_ar(y, X, subject, Z=Z, time=t, residual=residual)
        null = fit_mixed_ar(y, X, subject, Z=Z, time=t, residual="iid")
        b, se = fit.beta[1], fit.se[1]
        return dict(estimate=b, se=se, t=b / se, df=df, p=float(t_two_sided(b / se, df)),
                    effect_sd=b / np.sqrt(fit.sigma2), converged=fit.converged, engine="precisionwear",
                    rho=fit.rho, p_lrt_residual=lr_test(fit, null)["p"])
    try:
        term = random_slope("subject", subject, slope) if slope is not None else random_intercept("subject", subject)
        fit = fit_mixed(y, X, [term], method="reml")
        b, se, s2, ok, engine = fit.beta[1], fit.se[1], fit.sigma2, fit.converged, "wnirs"
    except np.linalg.LinAlgError:
        exog_re = np.column_stack([np.ones_like(y), slope]) if slope is not None else None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = MixedLM(y, X, groups=subject, exog_re=exog_re).fit(reml=True)
        b, se, s2, ok, engine = fit.fe_params[1], fit.bse_fe[1], fit.scale, fit.converged, "statsmodels"
    return dict(estimate=b, se=se, t=b / se, df=df, p=float(t_two_sided(b / se, df)), effect_sd=b / np.sqrt(s2),
                converged=bool(ok), engine=engine, rho=0.0, p_lrt_residual=np.nan)


def multilevel_phase_effect(study: Study, *, baseline: Labels = "baseline", treatment: Labels = "treatment",
                            modalities: Sequence[str] | None = None, measures: Sequence[str] | None = None,
                            tasks: Sequence[str] | None = None,
                            time_model: Literal["period", "linear"] = "period", periods: int | None = None,
                            subject_slopes: bool = True, time: TimeAxis = "order",
                            min_subjects: int = 2, residual: Residual = "iid") -> pd.DataFrame:
    """Treatment effect across people, with time modelled separately, by mixed model.

    Fits, per feature, ``value ~ treated + time terms + (1 [+ time] | subject)``
    by REML (:func:`wnirs.analysis.fit_mixed`):

    time_model="period"  one fixed effect per time point (or per bin when
                         ``periods`` is set): any shape of drift shared across
                         people, the stepped-wedge model. The treatment effect
                         is identified only by staggering or interleaving: at
                         each time it compares people who have switched with
                         people who have not. When every subject switches at
                         the same time, treatment is collinear with the period
                         effects and the fit is refused.
    time_model="linear"  one linear trend: identified in any design, but in a
                         blocked design only by the linearity assumption, and
                         a :class:`TimeConfoundWarning` says so.

    ``subject_slopes`` adds a random time slope per subject, so that people
    may drift at different rates around the shared time course.
    ``residual="ar1"``/``"car1"`` lets a person's session residuals be
    serially correlated on ``time`` (module docstring).

    What it can conclude: the average within-person step at the switch,
    beyond a time course common to all subjects (and, with subject slopes,
    beyond each person's own linear drift). What it cannot: separate
    treatment from drift that is specific to one person *and* coincides with
    their switch, nor from anything else that changes at the switch
    (expectation, session context). Fixed-effect p values use n - p residual
    df, which is generous with few subjects; read the estimate and its SE as
    the primary result.

    Returns
    -------
    DataFrame
        One row per feature: modality, task, measure, estimate, se, t, df, p,
        q (BH across features), effect_sd (estimate over the residual
        within-person SD), n_subjects, n_obs, time_model, converged, engine,
        residual, rho (residual autocorrelation; 0 for 'iid') and
        p_lrt_residual (likelihood-ratio p of that autocorrelation).
    """
    check_residual(residual)
    if time_model not in ("period", "linear"):
        raise ValueError(f"time_model must be 'period' or 'linear', not {time_model!r}.")
    diag = design_diagnostic(study, baseline=baseline, treatment=treatment, time=time, warn=False)
    n_both = int((diag.per_subject["n_baseline"].gt(0) & diag.per_subject["n_treatment"].gt(0)).sum())
    if n_both < min_subjects:
        raise UnidentifiedEffectError(
            f"A multilevel phase effect needs {min_subjects}+ subjects with sessions in both arms; got {n_both}. "
            f"For one person use phase_effects with order_adjusted_effects and within_phase_trends.")
    if diag.confounded and time_model == "period":
        raise UnidentifiedEffectError(
            "Every subject switches at the same time and no one alternates, so treatment is a function of "
            "time and a free time course absorbs it completely. Use time_model='linear' to estimate it "
            "under an assumed linear drift, and report that assumption.")
    if diag.confounded:
        warnings.warn("Blocked, simultaneous phases: the linear model separates treatment from time only by "
                      "assuming the drift is linear.", TimeConfoundWarning, stacklevel=2)

    F = feature_table(study, baseline, treatment, modalities=modalities, measures=measures, tasks=tasks,
                      time=time)
    rows = []
    for key, q in F.groupby(FEATURE, sort=True):
        y, x, t = q["value"].to_numpy(float), q["treated"].to_numpy(float), q["time"].to_numpy(float)
        subj = q["subject"].to_numpy()
        row = dict(zip(FEATURE, key)) | dict(n_subjects=len(np.unique(subj)), n_obs=y.size, time_model=time_model)
        X = np.column_stack([np.ones_like(y), x, _time_terms(t, time_model, periods)])
        if np.linalg.matrix_rank(X) < X.shape[1] or row["n_subjects"] < min_subjects:
            rows.append(row | dict(converged=False))
            continue
        rows.append(row | _fit_phase(y, X, subj, _poly(t, 1)[:, 0] if subject_slopes else None, t, residual))
    out = pd.DataFrame(rows).assign(residual=residual)
    for c in ("estimate", "se", "t", "df", "p", "effect_sd", "rho", "p_lrt_residual"):
        if c not in out:
            out[c] = np.nan
    out["q"] = fdr_bh(out["p"].to_numpy(float))
    cols = [*FEATURE, "estimate", "se", "t", "df", "p", "q", "effect_sd", "n_subjects", "n_obs", "time_model",
            "converged", "engine", "residual", "rho", "p_lrt_residual"]
    return out[cols]
