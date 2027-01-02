"""Does within-person coupling change smoothly over the course of a study?

:func:`~karun.coupling.phase_moderation` asks whether coupling differs between
two phases; this module asks whether it drifts without a switch -- a brain
measure that tracks mood more closely as treatment takes hold, or less as a
task becomes familiar. It is a time-varying effect model (TVEM; Tan et al.
2012, Psychol Methods 17:61) fitted as a multilevel regression on a B-spline
basis B_1..B_K of time t,

    y(i,t) = sum_k a_k B_k(t) + sum_k g_k B_k(t) (x(i,t) - xbar_i) + bB xbar_i + u_i [+ v_i (x - xbar_i)] + e(i,t),

so that the within-person coupling at time t is beta(t) = sum_k g_k B_k(t).
The basis sums to one at every t, so a constant beta is the special case of
equal g_k, and the model with a single within-person slope is nested in it.
The time terms a_k remove each outcome's own smooth trend, without which a
shared drift in y and x would pose as coupling that changes with time.

Inference. ``p_constant`` is a likelihood-ratio test of the curve against a
constant coupling (both fitted by maximum likelihood, K - 1 df); the curve and
its pointwise 95% band come from the REML fit and the coefficient covariance.
A pointwise band is not a simultaneous one: use it to read where the coupling
is, and ``p_constant`` to decide whether it changes. In simulations with a constant
coupling (200 runs each, nominal 5%) the test rejected at 4.5-6.5% with 6
people x 20 sessions, with or without person-specific slopes and with
serially correlated residuals modelled, and at 8% with 12 people x 15
sessions: slightly liberal with short series, as likelihood-ratio tests are. Time is measured from
each person's first session (sessions or days), so ``t`` means "this far into
the study" for everybody; with staggered calendars that is usually what is
wanted.

Flexibility. ``df`` is the number of basis functions (cubic, interior knots
at quantiles of t). The default, 4, allows a curve with one bend; more knots
need more sessions, and with 10-20 sessions per person anything beyond 5 is
mostly noise. The random slope is constant over time: person-specific
*changes* in coupling are not modelled.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats
from scipy.interpolate import BSpline

from ..core import Study
from ..design import DataShape, check, require
from ..conventions import TimeAxis
from ..longitudinal.data import time_axis
from ..longitudinal.mixed import fit_named
from ..longitudinal.mixed_ar import Residual
from ._pairs import centre, paired

DEGREE = 3


@dataclass
class TimeVaryingCoupling:
    """A within-person coupling curve over time.

    Attributes
    ----------
    curve : DataFrame
        t, beta, se, lo, hi (pointwise 95%) on a grid over the observed times.
    p_constant : float
        Likelihood-ratio p of the curve against one constant coupling.
    lr, df_test : float, int
        The test statistic and its df (number of basis functions - 1).
    beta_constant : Series
        estimate, se, p of the constant-coupling model, for comparison.
    knots : ndarray
        Full knot vector of the basis.
    """
    x: str
    y: str
    time: str
    curve: pd.DataFrame
    p_constant: float
    lr: float
    df_test: int
    beta_constant: pd.Series
    knots: np.ndarray
    n_subjects: int
    n_obs: int
    residual: str = "iid"
    rho: float = 0.0
    notes: list[str] = field(default_factory=list)

    def at(self, t: float | Sequence[float]) -> pd.DataFrame:
        """The coupling and its band at arbitrary times (linear interpolation on the curve grid)."""
        t = np.atleast_1d(np.asarray(t, float))
        c = self.curve
        return pd.DataFrame({"t": t, **{k: np.interp(t, c["t"], c[k]) for k in ("beta", "se", "lo", "hi")}})


def spline_basis(t: np.ndarray, df: int, *, knots: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Cubic B-spline basis with ``df`` columns at ``t`` (rows sum to one); returns (basis, knots).

    Interior knots sit at quantiles of ``t``; pass ``knots`` to evaluate an
    existing basis at new times.
    """
    t = np.asarray(t, float)
    if knots is None:
        if df < DEGREE + 1:
            raise ValueError(f"df must be at least {DEGREE + 1} for a cubic basis; got {df}.")
        lo, hi = float(t.min()), float(t.max())
        if not hi > lo:
            raise ValueError("Time does not vary; a time-varying coupling is undefined.")
        inner = np.quantile(t, np.linspace(0, 1, df - DEGREE + 1)[1:-1]) if df > DEGREE + 1 else np.array([])
        knots = np.concatenate([[lo] * (DEGREE + 1), inner, [hi] * (DEGREE + 1)])
    tt = np.clip(t, knots[0], knots[-1])
    B = BSpline.design_matrix(tt, knots, DEGREE).toarray()
    return B, knots


def time_varying_coupling(study: Study, x: str, y: str, *, df: int = 4, time: TimeAxis = "order",
                          task: str | None = None, random_slope: bool | None = None,
                          residual: Residual = "iid", grid: int = 50,
                          override: bool = False) -> TimeVaryingCoupling:
    """Fit the within-person coupling of ``y`` on ``x`` as a smooth function of time.

    Parameters
    ----------
    x, y : str
        Predictor and outcome features.
    df : int
        Number of cubic B-spline basis functions (4 = no interior knot).
    time : {'order', 'start'}
        Time since each person's first session, in sessions or days.
    random_slope : bool, optional
        Constant random within-person slope by subject; default when 3+ people.
    residual : {'iid', 'ar1', 'car1'}
        Serial correlation of a person's session residuals, on the same time axis.
    grid : int
        Number of points at which the curve is reported.
    """
    P, _ = paired(study, x, y, "time_varying_coupling", task=task, override=override)
    n_subj = P["subject"].nunique()
    P = P.assign(t=time_axis(P, time).to_numpy(float))
    P = P[np.isfinite(P["t"])].reset_index(drop=True)
    P["x_within"], P["x_between"] = centre(P, "x")
    B, knots = spline_basis(P["t"].to_numpy(), df)
    K = B.shape[1]
    tnames = [f"time_b{k}" for k in range(1, K)]                  # B_0 is absorbed by the intercept
    cnames = [f"x_within:b{k}" for k in range(K)]
    for k in range(1, K):
        P[tnames[k - 1]] = B[:, k]
    for k in range(K):
        P[cnames[k]] = B[:, k] * P["x_within"]

    shape = DataShape.from_table(P)
    if random_slope is None:
        random_slope = bool(check(study, "coupling_random_slope", shape=shape))
    elif random_slope:
        require(study, "coupling_random_slope", shape=shape, override=override)
    between = ["x_between"] if n_subj >= 2 else []
    group = "subject" if n_subj >= 2 else None
    serial = dict(residual=residual, time="t" if residual != "iid" else None)
    rs = random_slope and n_subj >= 2
    notes: list[str] = []

    # The random slope must be a fixed column: in the curve model carry the plain within slope, whose
    # basis representation is sum_k B_k * x_within, by replacing the first curve term with it.
    full_fixed = [*tnames, "x_within", *cnames[1:], *between]
    const_fixed = [*tnames, "x_within", *between]
    fit = fit_named(P, "y", full_fixed, group=group, slope="x_within" if rs else None, **serial)
    ml_full = fit_named(P, "y", full_fixed, group=group, slope="x_within" if rs else None, method="ml", **serial)
    ml_const = fit_named(P, "y", const_fixed, group=group, slope="x_within" if rs else None, method="ml",
                         **serial)
    const = fit_named(P, "y", const_fixed, group=group, slope="x_within" if rs else None, **serial)
    lr = max(2.0 * (ml_full.loglik - ml_const.loglik), 0.0)
    if not np.isfinite(lr):
        raise ValueError("The likelihood-ratio test is unavailable for this fit (one person without serial "
                         "residuals is fitted by least squares); use residual='ar1' or more people.")
    p = float(stats.chi2.sf(lr, K - 1))

    # beta(t) = g0 + sum_{k>=1} (g_k) B_k(t) with g0 the 'x_within' coefficient (B rows sum to 1).
    names = list(fit.coefficients["term"])
    idx = [names.index("x_within")] + [names.index(c) for c in cnames[1:]]
    cov = fit.model.cov_beta[np.ix_(idx, idx)]
    g = fit.coefficients["estimate"].to_numpy(float)[idx]
    tg = np.linspace(P["t"].min(), P["t"].max(), grid)
    Bg, _ = spline_basis(tg, df, knots=knots)
    L = np.column_stack([np.ones(grid), Bg[:, 1:]])
    beta = L @ g
    se = np.sqrt(np.einsum("ij,jk,ik->i", L, cov, L))
    dfw = float(fit.coef("x_within")["df"])
    q = stats.t.ppf(0.975, dfw)
    curve = pd.DataFrame({"t": tg, "beta": beta, "se": se, "lo": beta - q * se, "hi": beta + q * se})
    notes += fit.notes
    if (P.groupby("subject").size() < 2 * K).any():
        notes.append(f"some people have fewer than {2 * K} sessions for a {K}-function basis; the curve leans "
                     "on the others")
    return TimeVaryingCoupling(P.attrs["x"], P.attrs["y"], time, curve, p, lr, K - 1,
                               const.coef("x_within")[["estimate", "se", "p"]], knots, n_subj, fit.n_obs,
                               fit.residual, fit.rho, notes)
