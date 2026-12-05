"""Interrupted time series: change in level and in slope at the treatment switch.

A phase comparison (:func:`~precisionwear.intervention.phase_effects`) asks
whether treatment sessions differ from baseline sessions on average. An
interrupted time series (segmented regression; Wagner, Soumerai, Zhang &
Ross-Degnan 2002, J Clin Pharm Ther 27:299-309) asks how the *trajectory*
changes at the switch. Per person::

    y_k = b0 + b1 (t_k - t0) + b2 D_k + b3 (t_k - t0) D_k + e_k

with ``t0`` the time of the first (post-lag) treatment session and ``D`` the
treatment indicator (or a ramp from 0 to 1, below). Then

b0  level of the baseline trend at the switch;
b1  baseline slope (per unit of ``time``);
b2  **level change**: the jump at the switch over the extrapolated baseline;
b3  **slope change**: treatment-phase slope minus baseline slope.

``lag`` drops the first ``lag`` treatment sessions as a transition (the
effect is assumed to start after them); ``ramp`` lets the level change build
linearly over ``ramp + 1`` sessions instead of appearing at once, so ``b2``
is the full size reached after the ramp.

Autocorrelation
---------------
Sessions of one person are serially dependent (a slow state, a device that
drifts between sessions). Ordinary least squares then keeps unbiased
coefficients but understates their standard errors -- most for the slope
terms, whose regressors are themselves smooth in time -- and the
false-positive rate of the slope change climbs well above nominal (Huitema &
McKean 2000, Educ Psychol Meas 60:38-58). Two corrections are offered:

``se="ar1"`` (default)
    Generalised least squares with AR(1) errors on the session index. For
    each value of ``rho`` the series is Prais-Winsten transformed (Prais &
    Winsten 1954; the first session is kept); the estimates are then
    averaged over ``rho`` weighted by its restricted (REML) likelihood, and
    the variance includes the spread across ``rho``. Plugging in one
    estimated ``rho`` treats it as known, which in a series of 16-32
    sessions still leaves the false-positive rate well above nominal;
    integrating over it brings it back near nominal (E15). Coefficients are
    tested on ``n - p - 1`` df.
``se="hac"``
    OLS with Newey-West heteroskedasticity- and autocorrelation-consistent
    standard errors (Newey & West 1987, Econometrica 55:703-708; Bartlett
    kernel, ``maxlags`` default ``floor(4 (n/100)^(2/9))``), on ``n - p`` df.
    Makes no parametric assumption about the dependence, but is known to be
    anti-conservative in series as short as a person's session count.
``se="ols"``
    The naive standard errors, for comparison only.

E15 in the validation suite shows the false-positive rate and coverage of
each at the session counts these studies have.

What a slope change can and cannot conclude
-------------------------------------------
Within one person both ``b2`` and ``b3`` are defined against a counterfactual:
the baseline trend continued in a straight line. They therefore estimate a
treatment effect only if, without treatment, the series would have kept that
line. Practice effects that level off, habituation, seasonal change or a
device ageing all bend the trajectory, and a bend at the switch is exactly
what ``b3`` measures: a slope change is confounded with any curvature of the
drift, and the level change with any departure of the drift from linearity
around the switch. The baseline slope is estimated from the baseline
sessions alone, so a short baseline extrapolates poorly and the error grows
with the distance from the switch. Staggered switches across people
(:func:`multilevel_its`) make a drift shared by everybody visible but do not
remove drift that is specific to one person and coincides with their switch.
Read a slope change as "the trajectory bent at the switch" and treat the
causal reading as an assumption, checked by
:func:`~precisionwear.intervention.design_diagnostic` and
:func:`~precisionwear.intervention.within_phase_trends`.
"""
from __future__ import annotations

import inspect
import warnings
from typing import Literal, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from wnirs.analysis import fdr_bh

from ..core import Study
from ..design import DataShape, require
from ..longitudinal.mixed import fit_named
from ._common import FEATURE, Labels, TimeAxis, TimeConfoundWarning, UnidentifiedEffectError, feature_table
from .confound import design_diagnostic

SEMethod = Literal["ar1", "hac", "ols"]
TERMS = ("baseline_slope", "level_change", "slope_change")
_P = 4  # intercept, baseline slope, level, slope change


def segment_design(time: np.ndarray, treated: np.ndarray, *, lag: int = 0,
                   ramp: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Segmented-regression design matrix of one time-ordered series, and the rows it keeps.

    Columns: intercept, ``t - t0``, level (``D`` or its ramp), ``(t - t0) D``.
    Rows are kept unless they are among the first ``lag`` treatment sessions.
    Expects exactly one switch, from baseline to treatment.
    """
    t = np.asarray(time, float)
    d = np.asarray(treated, bool)
    if lag < 0 or ramp < 0:
        raise ValueError("lag and ramp must be non-negative.")
    k = np.cumsum(d) - 1                      # position among treatment sessions (0 = first)
    keep = ~d | (k >= lag)
    if not (d & keep).any():
        raise ValueError("No treatment session is left after the lag.")
    t0 = t[d & (k == lag)][0]
    level = np.where(d, np.minimum(1.0, (k - lag + 1) / (ramp + 1)), 0.0)
    X = np.column_stack([np.ones_like(t), t - t0, level, (t - t0) * d])
    return X[keep], keep


def _prais_winsten(rho: float, y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s = np.sqrt(1 - rho * rho)
    yt = np.concatenate([[s * y[0]], y[1:] - rho * y[:-1]])
    Xt = np.vstack([s * X[:1], X[1:] - rho * X[:-1]])
    return yt, Xt


def _reml_objective(rho: float, y: np.ndarray, X: np.ndarray) -> float:
    """-2 x restricted log-likelihood of AR(1) errors, up to a constant (sigma^2 profiled out)."""
    yt, Xt = _prais_winsten(rho, y, X)
    beta, *_ = np.linalg.lstsq(Xt, yt, rcond=None)
    r = yt - Xt @ beta
    n, p = X.shape
    return float((n - p) * np.log(r @ r) + np.linalg.slogdet(Xt.T @ Xt)[1] - np.log(1 - rho * rho))


RHO_GRID = np.linspace(-0.95, 0.95, 96)


def ar1_gls(y: np.ndarray, X: np.ndarray) -> dict:
    """GLS with AR(1) errors, integrating over the uncertainty in rho (see module docstring).

    For every rho on a grid the series is Prais-Winsten transformed and
    fitted by least squares; the fits are averaged with weights proportional
    to the restricted likelihood of rho (a flat prior on (-0.95, 0.95)), and
    the covariance is the weighted within-rho covariance plus the spread of
    the estimates across rho (the law of total variance). Plugging in the
    single REML estimate of rho instead treats it as known; at 16-32
    sessions that alone leaves the false-positive rate of the slope change
    at 7-14 % (E15). Returns beta, cov, df (``n - p - 1``) and rho (the REML
    estimate, the grid point of highest restricted likelihood).
    """
    n, p = X.shape
    dev = np.array([_reml_objective(r, y, X) for r in RHO_GRID])
    w = np.exp(-0.5 * (dev - dev.min()))
    w /= w.sum()
    betas, covs = np.empty((RHO_GRID.size, p)), np.empty((RHO_GRID.size, p, p))
    for k, rho in enumerate(RHO_GRID):
        yt, Xt = _prais_winsten(rho, y, X)
        betas[k], *_ = np.linalg.lstsq(Xt, yt, rcond=None)
        r = yt - Xt @ betas[k]
        covs[k] = r @ r / (n - p) * np.linalg.inv(Xt.T @ Xt)
    beta = w @ betas
    dev_b = betas - beta
    cov = np.tensordot(w, covs, axes=1) + (w[:, None] * dev_b).T @ dev_b
    return dict(beta=beta, cov=cov, df=n - p - 1, rho=float(RHO_GRID[np.argmin(dev)]))


def newey_west(y: np.ndarray, X: np.ndarray, maxlags: int | None = None) -> dict:
    """OLS with Newey-West (Bartlett) covariance, small-sample scaled by ``n / (n - p)``."""
    n, p = X.shape
    L = int(np.floor(4 * (n / 100) ** (2 / 9))) if maxlags is None else int(maxlags)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    u = (y - X @ beta)[:, None] * X
    S = u.T @ u
    for j in range(1, min(L, n - 1) + 1):
        G = u[j:].T @ u[:-j]
        S += (1 - j / (L + 1)) * (G + G.T)
    B = np.linalg.inv(X.T @ X)
    return dict(beta=beta, cov=n / (n - p) * B @ S @ B, df=n - p, rho=_lag1(y - X @ beta))


def ols_fit(y: np.ndarray, X: np.ndarray) -> dict:
    n, p = X.shape
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ beta
    return dict(beta=beta, cov=r @ r / (n - p) * np.linalg.inv(X.T @ X), df=n - p, rho=_lag1(r))


def _lag1(r: np.ndarray) -> float:
    r = r - r.mean()
    return float(r[1:] @ r[:-1] / (r @ r)) if r @ r > 0 else np.nan


_FITTERS = {"ar1": lambda y, X, L: ar1_gls(y, X), "hac": newey_west, "ols": lambda y, X, L: ols_fit(y, X)}


def segmented_regression(y, time, treated, *, se: SEMethod = "ar1", lag: int = 0, ramp: int = 0,
                         maxlags: int | None = None, ci: float = 0.95) -> dict:
    """Level and slope change of one time-ordered series (module docstring for the model).

    Parameters
    ----------
    y, time, treated : array-like
        One person's series in time order, one baseline block then one
        treatment block.
    se : {'ar1', 'hac', 'ols'}
    lag, ramp : int
    maxlags : int, optional
        Newey-West bandwidth (``se='hac'`` only).

    Returns
    -------
    dict
        n, n_baseline, n_treatment, rho, df, and for each of
        ``baseline_slope``, ``level_change``, ``slope_change``,
        ``post_slope``: the estimate and ``<term>_se``, ``_p``, ``_low``,
        ``_high``.
    """
    if se not in _FITTERS:
        raise ValueError(f"se must be one of {sorted(_FITTERS)}, not {se!r}.")
    y = np.asarray(y, float)
    X, keep = segment_design(time, treated, lag=lag, ramp=ramp)
    y = y[keep]
    d = np.asarray(treated, bool)[keep]
    if y.size < _P + 2:
        raise ValueError(f"{y.size} sessions cannot estimate a segmented regression with its error variance.")
    fit = _FITTERS[se](y, X, maxlags)
    beta, cov, df = fit["beta"], fit["cov"], fit["df"]
    tq = stats.t.ppf(0.5 + ci / 2, df)
    out = dict(n=y.size, n_baseline=int((~d).sum()), n_treatment=int(d.sum()), rho=fit["rho"], df=df)
    contrasts = {"baseline_slope": [0, 1, 0, 0], "level_change": [0, 0, 1, 0], "slope_change": [0, 0, 0, 1],
                 "post_slope": [0, 1, 0, 1]}
    for name, c in contrasts.items():
        c = np.asarray(c, float)
        est, s = float(c @ beta), float(np.sqrt(c @ cov @ c))
        out |= {name: est, f"{name}_se": s, f"{name}_p": float(2 * stats.t.sf(abs(est / s), df)),
                f"{name}_low": est - tq * s, f"{name}_high": est + tq * s}
    return out


def _person_series(q: pd.DataFrame, min_phase_sessions: int, lag: int) -> str | None:
    """Why one subject x feature series cannot be analysed (None when it can)."""
    d = q["treated"].to_numpy(bool)
    if d[0] or np.sum(np.diff(d.astype(int)) != 0) != 1:
        return "not a single baseline-to-treatment switch"
    if (~d).sum() < min_phase_sessions or d.sum() - lag < min_phase_sessions:
        return f"fewer than {min_phase_sessions} sessions in a phase"
    return None


def interrupted_time_series(study: Study, *, baseline: Labels = "baseline", treatment: Labels = "treatment",
                            modalities: Sequence[str] | None = None, measures: Sequence[str] | None = None,
                            tasks: Sequence[str] | None = None, se: SEMethod = "ar1", lag: int = 0,
                            ramp: int = 0, min_phase_sessions: int = 4, maxlags: int | None = None,
                            ci: float = 0.95, time: TimeAxis = "order", override: bool = False) -> pd.DataFrame:
    """Per-person segmented regression: change in level and in slope at the switch.

    Every subject x feature with one baseline block followed by one
    treatment block and at least ``min_phase_sessions`` sessions in each
    (after dropping ``lag`` transition sessions) is fitted with
    :func:`segmented_regression`. The study passes the design gate as
    ``interrupted_time_series`` first. Read the module docstring for what the
    level and slope changes can and cannot conclude.

    Returns
    -------
    DataFrame
        subject, modality, task, measure, n, n_baseline, n_treatment, rho
        (estimated lag-1 residual autocorrelation), df, se_method, and per
        term (baseline_slope, level_change, slope_change, post_slope) the
        estimate, ``_se``, ``_p``, ``_low``, ``_high``; ``level_change_q`` and
        ``slope_change_q`` are BH-FDR across features within subject. Series
        that could not be fitted are listed in ``attrs['skipped']`` with the reason.
    """
    F = feature_table(study, baseline, treatment, modalities=modalities, measures=measures, tasks=tasks,
                      time=time)
    require(study, "interrupted_time_series", shape=_shape(F), override=override)
    rows, skipped = [], []
    for key, q in F.groupby(["subject", *FEATURE], sort=True):
        q = q.sort_values("time", kind="stable")
        why = _person_series(q, min_phase_sessions, lag)
        if why is None:
            try:
                rows.append(dict(zip(["subject", *FEATURE], key)) | segmented_regression(
                    q["value"], q["time"], q["treated"], se=se, lag=lag, ramp=ramp, maxlags=maxlags, ci=ci))
                continue
            except (ValueError, np.linalg.LinAlgError) as e:
                why = str(e)
        skipped.append(dict(zip(["subject", *FEATURE], key)) | dict(reason=why))
    if not rows:
        raise ValueError("No subject x feature series could be fitted: "
                         + "; ".join(sorted({s['reason'] for s in skipped})))
    out = pd.DataFrame(rows).assign(se_method=se)
    for term in ("level_change", "slope_change"):
        out[f"{term}_q"] = out.groupby("subject")[f"{term}_p"].transform(lambda p: fdr_bh(p.to_numpy()))
    out.attrs["skipped"] = pd.DataFrame(skipped, columns=["subject", *FEATURE, "reason"])
    return out


def _shape(F: pd.DataFrame) -> DataShape:
    return DataShape.from_table(F.assign(order=F["time"]))


def _supports(param: str) -> bool:
    return param in inspect.signature(fit_named).parameters


def multilevel_its(study: Study, *, baseline: Labels = "baseline", treatment: Labels = "treatment",
                   modalities: Sequence[str] | None = None, measures: Sequence[str] | None = None,
                   tasks: Sequence[str] | None = None,
                   random_slope: Literal["level_change", "slope_change", "baseline_slope"] | None = "level_change",
                   residual: str = "iid", lag: int = 0, ramp: int = 0, min_phase_sessions: int = 4,
                   ci: float = 0.95, time: TimeAxis = "order", override: bool = False) -> pd.DataFrame:
    """Average level and slope change across people, by mixed model (piecewise growth).

    Fits, per feature, ``value ~ baseline_slope + level_change + slope_change
    + (1 + <random_slope> | subject)`` with each person's time measured from
    their own switch (:func:`~precisionwear.longitudinal.fit_named`, REML).
    The default random slope on the level change lets the treatment effect
    differ between people and tests it on ``G - 1`` df (the containment
    rule), so the average effect is not judged against session counts.

    ``residual`` is passed to :func:`~precisionwear.longitudinal.fit_named`:
    "ar1" (on the session positions) or "car1" (continuous-time, on
    ``time``) model serially correlated sessions; with the default "iid"
    the slope terms' SEs are too small when sessions are autocorrelated (see
    the module docstring, E13 and E15).

    What it can conclude: the average change in level and slope at the
    switch, against each person's own baseline line. What it cannot: when
    every person switches at the same time the shared time course and the
    switch coincide, and a :class:`TimeConfoundWarning` is issued; with
    staggered switches a curved drift common to all is still absorbed into
    the slope change of whoever is on the curve, because time enters
    linearly here.

    Returns
    -------
    DataFrame
        One row per feature x term: modality, task, measure, term, estimate,
        se, df, p, low, high, q (BH across features within term), n_subjects,
        n_obs, random_slope, residual, converged.
    """
    if random_slope is not None and random_slope not in TERMS:
        raise ValueError(f"random_slope must be one of {TERMS} or None, not {random_slope!r}.")
    if residual != "iid" and not _supports("residual"):
        raise NotImplementedError("This version of fit_named has no residual correlation option; "
                                  "use residual='iid' or the per-person interrupted_time_series(se='ar1').")
    F = feature_table(study, baseline, treatment, modalities=modalities, measures=measures, tasks=tasks,
                      time=time)
    require(study, "multilevel_its", shape=_shape(F), override=override)
    diag = design_diagnostic(study, baseline=baseline, treatment=treatment, time=time, warn=False)
    if diag.confounded:
        warnings.warn("Every subject switches at the same time: the level and slope changes are separated from "
                      "the time course only by assuming each person's baseline line would have continued.",
                      TimeConfoundWarning, stacklevel=2)
    rows = []
    for key, Q in F.groupby(FEATURE, sort=True):
        parts = []
        for sb, q in Q.groupby("subject", sort=True):
            q = q.sort_values("time", kind="stable")
            if _person_series(q, min_phase_sessions, lag) is not None:
                continue
            X, keep = segment_design(q["time"].to_numpy(float), q["treated"].to_numpy(bool), lag=lag, ramp=ramp)
            parts.append(pd.DataFrame(X[:, 1:], columns=list(TERMS)).assign(
                value=q["value"].to_numpy(float)[keep], subject=sb, time=q["time"].to_numpy(float)[keep]))
        base = dict(zip(FEATURE, key)) | dict(random_slope=random_slope, residual=residual)
        if len(parts) < 2:
            continue
        D = pd.concat(parts, ignore_index=True)
        kw = {"residual": residual, **({"time": "time"} if _supports("time") else {})} if residual != "iid" else {}
        try:
            fit = fit_named(D, "value", list(TERMS), group="subject", slope=random_slope, **kw)
        except (ValueError, np.linalg.LinAlgError):
            continue
        conv = not any("non-convergence" in n for n in fit.notes)
        for term in TERMS:
            c = fit.coef(term)
            h = stats.t.ppf(0.5 + ci / 2, c["df"]) * c["se"]
            rows.append(base | dict(term=term, estimate=c["estimate"], se=c["se"], df=c["df"], p=c["p"],
                                    low=c["estimate"] - h, high=c["estimate"] + h, n_subjects=len(parts),
                                    n_obs=len(D), converged=conv))
    if not rows:
        raise UnidentifiedEffectError(f"No feature has two or more subjects with a single switch and "
                                      f"{min_phase_sessions}+ sessions in each phase.")
    out = pd.DataFrame(rows)
    out["q"] = out.groupby("term")["p"].transform(lambda p: fdr_bh(p.to_numpy()))
    return out[[*FEATURE, "term", "estimate", "se", "df", "p", "low", "high", "q", "n_subjects", "n_obs",
                "random_slope", "residual", "converged"]]
