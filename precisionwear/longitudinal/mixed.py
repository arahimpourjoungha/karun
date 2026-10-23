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
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from wnirs.analysis import MixedFit, fit_mixed
from wnirs.analysis.mixed import random_intercept, random_slope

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
    kind : {'mixed', 'ols'}
    """
    coefficients: pd.DataFrame
    random: dict[str, pd.DataFrame]
    sigma2: float
    n_obs: int
    n_groups: int
    kind: str
    model: MixedFit | None = None
    notes: list[str] = field(default_factory=list)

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
              method: Literal["reml", "ml"] = "reml") -> NamedFit:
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
    """
    cols = [y, *fixed] + ([group] if group else [])
    d = data[cols].copy()
    num = [y, *fixed]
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
    return NamedFit(coef, {group: pd.DataFrame(fit.psi[group], index=eff, columns=eff)}, fit.sigma2, len(yv),
                    n_groups, "mixed", fit, notes)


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
