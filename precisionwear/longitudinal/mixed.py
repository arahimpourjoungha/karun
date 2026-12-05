"""Mixed models with named terms, on top of :func:`wnirs.analysis.fit_mixed`.

``fit_mixed`` works on a bare design matrix and returns coefficients by
position. Reading "the slope" as ``beta[-1]`` is correct until somebody adds a
covariate, after which it silently reports the covariate. Every coefficient
here is looked up by the name of the column it came from, and asking for a
term that is not in the model raises.

With a single group (one person) a random intercept is not identified --
its variance is a variance of one number -- so the model is fitted by
ordinary least squares and labelled as such.

Degrees of freedom. A fixed effect is tested against the units it varies
over, not against the observation count (the "between-within" rule):
the intercept and predictors that are constant within every group are
between-group effects, with ``G - p_between`` df (G groups, ``p_between``
between-group columns including the intercept); every within-group
predictor gets ``n - G - p_within``, except one with a random slope, which
is estimated from G group slopes and gets ``G - 1`` (the containment rule).
Testing them all on ``n - p``, as a
bare mixed-model fit does, treats 150 sessions of 10 people as 150
independent people and inflates false positives for exactly the effects that
vary between people (a within-person coupling with person-specific slopes at
10 people: about 10% at a nominal 5%).

Residuals. ``residual="iid"`` (the default) takes the occasion residuals as
independent. ``"ar1"`` and ``"car1"`` let them be serially correlated within
a person, on the position or the elapsed time of the sessions
(:mod:`precisionwear.longitudinal.mixed_ar`); the same df rules apply, and
the fit carries a likelihood-ratio test against independent residuals.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from wnirs.analysis import MixedFit, fit_mixed
from wnirs.analysis.mixed import random_intercept, random_slope

from .mixed_ar import ArMixedFit, Residual, check_residual, fit_mixed_ar, lr_test

COEF_COLUMNS = ["term", "estimate", "se", "t", "df", "p"]


@dataclass
class NamedFit:
    """A fitted model whose coefficients are addressed by name.

    Attributes
    ----------
    coefficients : DataFrame
        term, estimate, se, t, df, p (two-sided t test on ``df``; see the
        module docstring for how df is assigned).
    random : dict
        Grouping factor -> covariance of its random effects, rows/columns
        named ('intercept' and the slope variable).
    sigma2 : float
        Residual variance.
    kind : {'mixed', 'ols', 'gls'}
        'gls': one group with serially correlated residuals.
    residual : {'iid', 'ar1', 'car1'}
    rho : float
        Estimated residual autocorrelation (0 for 'iid').
    loglik, aic, bic : float
        Of the fitted model (NaN for OLS).
    lrt : dict, optional
        With a serially correlated residual: the likelihood-ratio test
        against the same model with independent residuals
        (:func:`~precisionwear.longitudinal.mixed_ar.lr_test`).
    """
    coefficients: pd.DataFrame
    random: dict[str, pd.DataFrame]
    sigma2: float
    n_obs: int
    n_groups: int
    kind: str
    model: MixedFit | ArMixedFit | None = None
    notes: list[str] = field(default_factory=list)
    residual: str = "iid"
    rho: float = 0.0
    loglik: float = np.nan
    aic: float = np.nan
    bic: float = np.nan
    lrt: dict | None = None

    def coef(self, term: str) -> pd.Series:
        """estimate, se, t, p of ``term``; KeyError if the model has no such term."""
        c = self.coefficients.set_index("term")
        if term not in c.index:
            raise KeyError(f"The model has no term {term!r}; terms: {list(c.index)}.")
        return c.loc[term]

    def variance(self, group: str, effect: str = "intercept") -> float:
        """Random-effect variance of ``effect`` within ``group`` (NaN when not in the model)."""
        P = self.random.get(group)
        return float(P.loc[effect, effect]) if P is not None and effect in P.index else np.nan


def fit_named(data: pd.DataFrame, y: str, fixed: Sequence[str], *, group: str | None = None,
              slope: str | None = None, intercept: bool = True,
              method: Literal["reml", "ml"] = "reml", residual: Residual = "iid",
              time: str | None = None) -> NamedFit:
    """Fit ``y ~ [1 +] fixed + (1 [+ slope] | group)`` by REML (or OLS for one group).

    Parameters
    ----------
    data : DataFrame
        Already-computed predictor columns; rows with a non-finite value in
        any used column are dropped.
    fixed : sequence of str
        Fixed-effect columns, reported under these names (plus 'intercept').
    group : str, optional
        Grouping column for the random intercept. ``None``, or a single level,
        gives OLS.
    slope : str, optional
        A fixed-effect column that also gets a random slope by ``group`` (with a
        full intercept-slope covariance).
    residual : {'iid', 'ar1', 'car1'}
        Residual correlation within a group: independent (default), AR(1)
        on the sessions' positions in ``time`` order, or continuous-time
        AR(1) on ``time`` itself (see :mod:`~precisionwear.longitudinal.mixed_ar`).
        With one group a serially correlated residual gives generalised least
        squares on ``n - p`` df instead of OLS.
    time : str, optional
        Column holding each row's time (session order, or days); required
        unless ``residual='iid'``.
    """
    check_residual(residual)
    if residual != "iid" and time is None:
        raise ValueError(f"residual={residual!r} needs a time column.")
    extra = [time] if residual != "iid" and time not in (y, *fixed) else []
    cols = [y, *fixed, *extra] + ([group] if group else [])
    d = data[cols].copy()
    num = [y, *fixed, *extra]
    d = d[np.all(np.isfinite(d[num].to_numpy(float)), axis=1)]
    names = (["intercept"] if intercept else []) + list(fixed)
    X = np.column_stack(([np.ones(len(d))] if intercept else []) + [d[c].to_numpy(float) for c in fixed])
    yv = d[y].to_numpy(float)
    if X.shape[0] <= X.shape[1]:
        raise ValueError(f"{X.shape[0]} complete observation(s) cannot estimate {X.shape[1]} fixed effects.")
    if np.linalg.matrix_rank(X) < X.shape[1]:
        raise ValueError(f"The fixed effects {names} are collinear in these data; drop one.")
    if slope is not None and slope not in fixed:
        raise ValueError(f"The random slope {slope!r} must also be a fixed effect.")
    n_groups = int(d[group].nunique()) if group else 1
    if residual != "iid":
        return _fit_serial(d, X, yv, names, group, slope, method, residual, time, n_groups)
    if n_groups < 2:
        return _ols(X, yv, names)
    g = d[group].astype(str).to_numpy()
    term = random_slope(group, g, d[slope].to_numpy(float)) if slope else random_intercept(group, g)
    fit = fit_mixed(yv, X, [term], method=method)
    eff = ["intercept", slope] if slope else ["intercept"]
    df = _between_within_df(X, g, names)
    if slope is not None:
        df[names.index(slope)] = max(n_groups - 1, 1)
    coef = pd.DataFrame({"term": names, "estimate": fit.beta, "se": fit.se, "t": fit.tstat, "df": df,
                         "p": 2 * stats.t.sf(np.abs(fit.tstat), df)})
    notes = [] if fit.converged else ["the optimiser reported non-convergence"]
    k = X.shape[1] + (3 if slope else 1) + 1
    return NamedFit(coef, {group: pd.DataFrame(fit.psi[group], index=eff, columns=eff)}, fit.sigma2, len(yv),
                    n_groups, "mixed", fit, notes, loglik=fit.loglik, aic=-2 * fit.loglik + 2 * k, bic=fit.bic)


def _fit_serial(d: pd.DataFrame, X: np.ndarray, yv: np.ndarray, names: list[str], group: str | None,
                slope: str | None, method: str, residual: str, time: str, n_groups: int) -> NamedFit:
    """The model of :func:`fit_named` with AR(1)/CAR(1) residuals, and its LR test against iid residuals."""
    g = d[group].astype(str).to_numpy() if group else np.zeros(len(d), int)
    t = d[time].to_numpy(float)
    mixed = n_groups >= 2
    Z = (np.column_stack([np.ones(len(d)), d[slope].to_numpy(float)]) if slope else np.ones((len(d), 1))) \
        if mixed else None
    fit = fit_mixed_ar(yv, X, g, Z=Z, time=t, residual=residual, method=method)
    null = fit_mixed_ar(yv, X, g, Z=Z, time=t, residual="iid", method=method)
    if mixed:
        df = _between_within_df(X, g, names)
        if slope is not None:
            df[names.index(slope)] = max(n_groups - 1, 1)
        eff = ["intercept", slope] if slope else ["intercept"]
        random = {group: pd.DataFrame(fit.psi, index=eff, columns=eff)}
    else:
        df, random = np.full(len(names), float(len(yv) - X.shape[1])), {}
    coef = pd.DataFrame({"term": names, "estimate": fit.beta, "se": fit.se, "t": fit.tstat, "df": df,
                         "p": 2 * stats.t.sf(np.abs(fit.tstat), df)})
    notes = [] if fit.converged else ["the optimiser reported non-convergence"]
    if not mixed:
        notes.append(f"one group: generalised least squares with {residual} residuals, no random effects")
    return NamedFit(coef, random, fit.sigma2, len(yv), n_groups, "mixed" if mixed else "gls", fit, notes,
                    residual=residual, rho=fit.rho, loglik=fit.loglik, aic=fit.aic, bic=fit.bic,
                    lrt=lr_test(fit, null))


def _between_within_df(X: np.ndarray, groups: np.ndarray, names: list[str]) -> np.ndarray:
    """Per-column df by the between-within rule (module docstring), before any random-slope adjustment."""
    n, G = X.shape[0], np.unique(groups).size
    spread = pd.DataFrame(X).groupby(groups).agg(lambda c: np.ptp(c.to_numpy())).max().to_numpy()
    between = spread <= 1e-12 * np.maximum(1.0, np.abs(X).max(axis=0))
    p_between, p_within = int(between.sum()), int((~between).sum())
    return np.maximum(np.where(between, G - p_between, n - G - p_within).astype(float), 1.0)


def _ols(X: np.ndarray, y: np.ndarray, names: list[str]) -> NamedFit:
    n, p = X.shape
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    s2 = float(resid @ resid / (n - p))
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = beta / se
    coef = pd.DataFrame({"term": names, "estimate": beta, "se": se, "t": t, "df": float(n - p),
                         "p": 2 * stats.t.sf(np.abs(t), n - p)})
    return NamedFit(coef, {}, s2, n, 1, "ols", None, ["one group: ordinary least squares, no random effects"])
