"""Location-scale models: does treatment, time or a trait change how much a person fluctuates?

In dense-sampling studies the size of a person's session-to-session swings is
often the clinical quantity (emotional lability in mood and attention disorders, for instance), not a
nuisance. A standard mixed model assumes one residual variance for everybody
at every session, so it cannot say whether a treatment steadies a person; it
only says whether it moves their average. A location-scale model gives the
variance its own regression.

One person (heteroscedastic regression; Harvey 1976, Verbyla 1993)::

    y_t = x_t' b + e_t,        log var(e_t) = w_t' a

``a`` holds, for example, the treatment effect on the log variance:
``exp(a_treated / 2)`` is the ratio of residual SDs, treatment over baseline.
Fitted by REML by default (the mean is profiled out by weighted least squares
and ``log |X' S X|`` corrects the variance for the fitted mean, Verbyla 1993),
since ML variances are biased down by about ``p / n`` and that bias does not
cancel between phases of unequal length. Scale terms are tested by Wald t on
``n - p - q`` df (p mean and q scale columns) and by likelihood ratio.

Several people (mixed-effects location scale model, MELS; Hedeker,
Mermelstein & Demirtas 2008, *Biometrics* 64:627-634; Hedeker, Mermelstein &
Demirtas 2012, *Statistics in Medicine* 31:3328-3336)::

    y_ij = x_ij' b + z_ij' u_i + e_ij,     log var(e_ij) = w_ij' a + omega_i
    (omega_i, u_i) ~ N(0, Sigma)

``u_i`` is the person's random location (intercept, optionally a slope) and
``omega_i`` their random scale: how much more or less than predicted this
person fluctuates. ``sd(omega)`` is the between-person spread of volatility
and ``corr(u_0, omega)`` whether people who are higher on average also swing
more. Given ``omega_i`` the model is a linear mixed model, so the location
effects integrate out in closed form (Woodbury identity) and only a 1-D
integral over ``omega_i`` remains; it is done by adaptive Gauss-Hermite
quadrature centred at each person's posterior mode (Liu & Pierce 1994;
``n_quad=1`` is the Laplace approximation). Estimation is full ML;
standard errors come from the observed information (numerical Hessian).
Empirical-Bayes estimates of each person's location and scale are posterior
means under the fitted model; they shrink towards the population, more so
for people with few sessions.

Degrees of freedom. Fixed effects get the between-within df of
:func:`~precisionwear.longitudinal.fit_named`, applied to the location and
the scale submodels separately: the intercepts and person-level covariates
(constant within every person) are tested on ``G - p_between`` df, because
their information comes from G people, not from the observation count;
within-person covariates (phase, time) on ``n - G - p_within``; a location
term with a random slope on ``G - 1``. The MELS assumes a scale effect is
the same for everyone. When it is not (one person steadied by treatment,
another not), a within-person scale test treats a varying effect as fixed
and is anti-conservative with few people, so the wrapper also reports the
two-stage summary-statistics test: each person's own heteroscedastic
estimate, then a one-sample t test across people on ``G - 1`` df, which is
valid whether or not effects differ (validation E14 measures both).

What the design supports (:mod:`precisionwear.design`). A between-person
variance of volatility from three people is the variance of three numbers,
so the random-scale model needs ``MIN_PEOPLE_RANDOM_SCALE`` people; below
that :func:`location_scale` fits each person separately and says so. The
correlation of location and scale needs more still: below
``MIN_PEOPLE_CORRELATION`` people it is reported with a note.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Sequence

import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.special import logsumexp

from ..core import Study
from ..design import CATALOGUE, DataShape, DesignError, Requirement, check, register, require
from ..design.gate import MULTI_PERSON, PRECISION
from ._gated import gated_table
from .data import TimeAxis, feature_wide, resolve_features, time_axis
from .mixed import _between_within_df

COEF_COLUMNS = ["submodel", "term", "estimate", "se", "t", "df", "p"]
MIN_SESSIONS = 10
MIN_PEOPLE_RANDOM_SCALE = 8
MIN_PEOPLE_CORRELATION = 20
LOG2PI = float(np.log(2 * np.pi))

for _r in (
    Requirement("location_scale", PRECISION, MIN_SESSIONS, 1,
                "Heteroscedastic model of one feature: covariates on its mean and on its log within-person "
                "variance (does treatment change how much a person fluctuates?)."),
    Requirement("location_scale_random_scale", MULTI_PERSON, MIN_SESSIONS, MIN_PEOPLE_RANDOM_SCALE,
                "Mixed-effects location-scale model: between-person variance of volatility and its correlation "
                "with the person's level."),
):
    if _r.name not in CATALOGUE:
        register(_r)


# ---- shared helpers ------------------------------------------------------------------------------------

def _design(data: pd.DataFrame, cols: Sequence[str]) -> tuple[np.ndarray, list[str]]:
    """Intercept plus ``cols`` as a float matrix, with names."""
    X = np.column_stack([np.ones(len(data))] + [data[c].to_numpy(float) for c in cols])
    return X, ["intercept", *cols]


def _complete(data: pd.DataFrame, y: str, cols: Sequence[str], extra: Sequence[str] = ()) -> pd.DataFrame:
    used = list(dict.fromkeys([y, *cols]))
    d = data[used + [c for c in extra if c not in used]].copy()
    return d[np.all(np.isfinite(d[used].to_numpy(float)), axis=1)].reset_index(drop=True)


def _check_rank(M: np.ndarray, names: list[str], what: str) -> None:
    if M.shape[0] <= M.shape[1]:
        raise ValueError(f"{M.shape[0]} observation(s) cannot estimate {M.shape[1]} {what} coefficients.")
    if np.linalg.matrix_rank(M) < M.shape[1]:
        raise ValueError(f"The {what} terms {names} are collinear in these data; drop one.")


def _coef_table(submodel: str, names: list[str], est: np.ndarray, se: np.ndarray, df: np.ndarray) -> pd.DataFrame:
    with np.errstate(divide="ignore", invalid="ignore"):
        t = est / se
    df = np.broadcast_to(np.asarray(df, float), est.shape)
    return pd.DataFrame({"submodel": submodel, "term": names, "estimate": est, "se": se, "t": t, "df": df,
                         "p": 2 * stats.t.sf(np.abs(t), df)})


def _hessian(f, x: np.ndarray, rel: float = 1e-4) -> np.ndarray:
    """Central-difference Hessian of a scalar function (steps relative to the parameter size)."""
    x = np.asarray(x, float)
    h = rel * np.maximum(1.0, np.abs(x))
    k = x.size
    H = np.empty((k, k))
    f0 = f(x)
    E = np.diag(h)
    for i in range(k):
        H[i, i] = (f(x + 2 * E[i]) - 2 * f0 + f(x - 2 * E[i])) / (4 * h[i] ** 2)
        for j in range(i):
            H[i, j] = H[j, i] = (f(x + E[i] + E[j]) - f(x + E[i] - E[j]) - f(x - E[i] + E[j])
                                 + f(x - E[i] - E[j])) / (4 * h[i] * h[j])
    return H


def _gradient(f, x: np.ndarray, rel: float = 1e-5) -> np.ndarray:
    h = rel * np.maximum(1.0, np.abs(x))
    g = np.empty(x.size)
    for i in range(x.size):
        e = np.zeros(x.size)
        e[i] = h[i]
        g[i] = (f(x + e) - f(x - e)) / (2 * h[i])
    return g


def _inverse(H: np.ndarray) -> np.ndarray:
    """Inverse of an information matrix; NaN where it is not positive definite (a boundary estimate)."""
    try:
        np.linalg.cholesky(H)
        return np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return np.full_like(H, np.nan)


def chi_bar_square_p(lr: float, df: int) -> float:
    """p value of a likelihood ratio for a variance on its boundary: 50:50 mixture of chi2(df-1) and chi2(df).

    Testing ``sd(omega) = 0`` also removes its ``df - 1`` covariances with
    the random location effects (Self & Liang 1987; Stram & Lee 1994).
    """
    lr = max(float(lr), 0.0)
    lower = (1.0 if lr <= 0 else 0.0) if df == 1 else stats.chi2.sf(lr, df - 1)
    return float(0.5 * lower + 0.5 * stats.chi2.sf(lr, df))


# ---- one person: heteroscedastic regression ----------------------------------------------------------

@dataclass
class HeteroscedasticFit:
    """A heteroscedastic linear model of one series.

    Attributes
    ----------
    coefficients : DataFrame
        submodel ('mean' or 'scale'), term, estimate, se, t, df, p. Scale
        estimates are on the log-variance scale: ``exp(estimate / 2)`` is a
        ratio of residual SDs per unit of the term.
    loglik : float
        Maximised (restricted, under REML) log likelihood.
    """
    coefficients: pd.DataFrame
    loglik: float
    method: str
    n_obs: int
    converged: bool
    mean_terms: list[str]
    scale_terms: list[str]
    notes: list[str] = field(default_factory=list)

    def coef(self, submodel: Literal["mean", "scale"], term: str) -> pd.Series:
        """estimate, se, t, df, p of ``term`` in ``submodel``; KeyError if the model has no such term."""
        c = self.coefficients[self.coefficients["submodel"] == submodel].set_index("term")
        if term not in c.index:
            raise KeyError(f"The {submodel} model has no term {term!r}; terms: {list(c.index)}.")
        return c.loc[term]


def _hetero_parts(a: np.ndarray, y: np.ndarray, X: np.ndarray, W: np.ndarray):
    s = np.exp(-(W @ a))
    XtSX = X.T @ (X * s[:, None])
    b = np.linalg.solve(XtSX, X.T @ (s * y))
    return b, y - X @ b, s, XtSX


def _hetero_negll(a, y, X, W, reml: bool) -> float:
    b, r, s, XtSX = _hetero_parts(a, y, X, W)
    val = (W @ a).sum() + (r * r * s).sum()
    n = y.size - (X.shape[1] if reml else 0)
    if reml:
        val += np.linalg.slogdet(XtSX)[1]
    return 0.5 * (val + n * LOG2PI)


def _hetero_score(a, y, X, W, reml: bool) -> np.ndarray:
    """Gradient of the negative (restricted) log likelihood in ``a`` (Verbyla 1993)."""
    b, r, s, XtSX = _hetero_parts(a, y, X, W)
    lev = s * np.einsum("ij,jk,ik->i", X, np.linalg.inv(XtSX), X) if reml else 0.0
    return 0.5 * W.T @ (1.0 - r * r * s - lev)


def fit_heteroscedastic(data: pd.DataFrame, y: str, mean: Sequence[str] = (), scale: Sequence[str] = (), *,
                        method: Literal["reml", "ml"] = "reml") -> HeteroscedasticFit:
    """Fit ``y ~ 1 + mean`` with ``log var(e) ~ 1 + scale`` for one series.

    Parameters
    ----------
    data : DataFrame
        One person's sessions with already-computed predictor columns; rows
        with a non-finite value in any used column are dropped.
    mean, scale : sequence of str
        Columns of the mean and of the log-variance model (both get an
        intercept).
    method : {'reml', 'ml'}
        REML (default) corrects the variances for the fitted mean; use ML only
        to compare models whose mean terms differ by likelihood ratio.

    Notes
    -----
    Assumes independent, normal residuals given the covariates. Session-to-
    session autocorrelation inflates the apparent precision of every
    coefficient, so the tests are optimistic for strongly autocorrelated
    series; a drift in the mean that is not modelled shows up as a change in
    variance between phases.
    """
    mean, scale = list(mean), list(scale)
    d = _complete(data, y, [*mean, *scale])
    X, xn = _design(d, mean)
    W, wn = _design(d, scale)
    _check_rank(X, xn, "mean")
    _check_rank(W, wn, "scale")
    yv = d[y].to_numpy(float)
    n, p, q = yv.size, X.shape[1], W.shape[1]
    if n <= p + q:
        raise ValueError(f"{n} observations cannot estimate {p} mean and {q} scale coefficients.")
    reml = method == "reml"
    r0 = yv - X @ np.linalg.lstsq(X, yv, rcond=None)[0]
    a0 = np.linalg.lstsq(W, np.log(r0 ** 2 + 1e-12 * np.var(yv) + 1e-300) + 1.27, rcond=None)[0]
    res = optimize.minimize(_hetero_negll, a0, args=(yv, X, W, reml), jac=_hetero_score, method="BFGS",
                            options={"gtol": 1e-8, "maxiter": 500})
    a = res.x
    b, _, s, XtSX = _hetero_parts(a, yv, X, W)
    Ha = _hessian_from_score(lambda z: _hetero_score(z, yv, X, W, reml), a)
    se_a = np.sqrt(np.diag(_inverse(Ha)))
    se_b = np.sqrt(np.diag(np.linalg.inv(XtSX)))
    df = float(n - p - q)
    coef = pd.concat([_coef_table("mean", xn, b, se_b, df), _coef_table("scale", wn, a, se_a, df)],
                     ignore_index=True)
    converged = bool(np.max(np.abs(_hetero_score(a, yv, X, W, reml))) < 1e-4 * max(1.0, n ** 0.5))
    notes = [] if converged else ["the optimiser did not converge"]
    return HeteroscedasticFit(coef, -float(res.fun), method, n, converged, mean, scale, notes)


def _hessian_from_score(score, x: np.ndarray, rel: float = 1e-6) -> np.ndarray:
    h = rel * np.maximum(1.0, np.abs(x))
    H = np.column_stack([(score(x + h[i] * np.eye(x.size)[i]) - score(x - h[i] * np.eye(x.size)[i])) / (2 * h[i])
                         for i in range(x.size)])
    return 0.5 * (H + H.T)


def scale_lr_test(full, reduced) -> dict:
    """Likelihood-ratio test of nested fits of the same data (same method; REML needs the same mean terms).

    For a :class:`MELSFit` without a random scale against one with it, use
    :meth:`MELSFit.random_scale_test`, which uses the boundary mixture.
    """
    if full.method != reduced.method:
        raise ValueError("Both fits must use the same estimation method.")
    if full.method == "reml" and full.mean_terms != reduced.mean_terms:
        raise ValueError("REML likelihoods are comparable only between fits with the same mean terms; refit by ML.")
    k = len(full.coefficients) - len(reduced.coefficients)
    k += getattr(full, "n_random", 0) - getattr(reduced, "n_random", 0)
    if k <= 0:
        raise ValueError("The first fit must have more parameters than the second.")
    lr = 2 * (full.loglik - reduced.loglik)
    return {"lr": float(lr), "df": int(k), "p": float(stats.chi2.sf(max(lr, 0.0), k))}


# ---- several people: the mixed-effects location-scale model -------------------------------------------

class _Panel:
    """Observations padded into a (people x max sessions) layout for vectorised quadrature."""

    def __init__(self, y: np.ndarray, X: np.ndarray, W: np.ndarray, Z: np.ndarray, groups: np.ndarray):
        codes, self.labels = pd.factorize(pd.Series(groups).astype(str), sort=True)
        self.codes = codes
        self.n_i = np.bincount(codes).astype(float)
        self.pos = pd.Series(codes).groupby(codes).cumcount().to_numpy()
        G, nmax = self.labels.size, int(self.n_i.max())
        self.shape = (G, nmax)
        self.y, self.X, self.W = y, X, W
        self.M = self.scatter(np.ones(y.size))
        self.Zp = np.zeros((G, nmax, Z.shape[1]))
        self.Zp[codes, self.pos] = Z
        self.ZZ = self.Zp[..., :, None] * self.Zp[..., None, :]

    def scatter(self, v: np.ndarray) -> np.ndarray:
        out = np.zeros(self.shape)
        out[self.codes, self.pos] = v
        return out


class _MELS:
    """Negative log marginal likelihood of a MELS and the pieces the fit and EB estimates need.

    Parameters ``theta = [b, a, chol]``: ``chol`` fills, row by row, the lower
    triangle of the Cholesky factor of Sigma (diagonal on the log scale), with
    the random scale first (``omega``, then the location effects), so that
    ``sd(omega)`` is ``exp(theta[p + r])`` and the location effects given
    ``omega`` are ``N(c omega, S)`` with ``c = L[1:, 0] / L[0, 0]`` and
    ``S = L[1:, 1:] L[1:, 1:]'``. Without a random scale only the location
    block is present.
    """

    def __init__(self, panel: _Panel, random_scale: bool, n_quad: int):
        self.P = panel
        self.p, self.r, self.q = panel.X.shape[1], panel.W.shape[1], panel.Zp.shape[2]
        self.random_scale = random_scale
        self.k = self.q + int(random_scale)
        self.n_chol = self.k * (self.k + 1) // 2
        self.x, self.w = np.polynomial.hermite.hermgauss(n_quad)
        self.mode = np.zeros(panel.shape[0])

    def unpack(self, theta: np.ndarray):
        p, r, k = self.p, self.r, self.k
        b, a = theta[:p], theta[p:p + r]
        L = np.zeros((k, k))
        L[np.tril_indices(k)] = theta[p + r:]
        L[np.diag_indices(k)] = np.exp(np.diag(L))
        return b, a, L

    def sigma(self, theta: np.ndarray) -> np.ndarray:
        L = self.unpack(theta)[2]
        return L @ L.T

    def _pieces(self, theta):
        b, a, L = self.unpack(theta)
        R = self.P.scatter(self.P.y - self.P.X @ b)
        LA = self.P.scatter(self.P.W @ a)
        if self.random_scale:
            s_om, c, Lu = L[0, 0], L[1:, 0] / L[0, 0], L[1:, 1:]
        else:
            s_om, c, Lu = 0.0, np.zeros(self.q), L
        return R, LA, s_om, c, Lu @ Lu.T

    def conditional(self, R, LA, omega, c, S):
        """log p(y_i | omega) for every person and every value in ``omega`` (G x K)."""
        P = self.P
        M = P.M[:, None, :]
        invd = M * np.exp(-(LA[:, None, :] + omega[..., None]))
        mu = c[None, None, :] * omega[..., None]
        e = R[:, None, :] - np.einsum("gnq,gkq->gkn", P.Zp, mu)
        g = np.einsum("gnq,gkn->gkq", P.Zp, invd * e)
        if self.q == 1:                                    # random intercept: scalar Sherman-Morrison
            A = 1.0 + S[0, 0] * invd.sum(-1)[..., None, None]
            sol = S[0, 0] * g / A[..., 0]
            logdet_A = np.log(A[..., 0, 0])
        else:
            Mz = np.einsum("gkn,gnqr->gkqr", invd, P.ZZ)
            A = np.eye(self.q) + np.einsum("qs,gksr->gkqr", S, Mz)
            sol = np.linalg.solve(A, np.einsum("qs,gks->gkq", S, g)[..., None])[..., 0]
            logdet_A = np.linalg.slogdet(A)[1]
        quad = (invd * e * e).sum(-1) - (g * sol).sum(-1)
        logdet = (P.M * LA).sum(1)[:, None] + P.n_i[:, None] * omega + logdet_A
        return -0.5 * (P.n_i[:, None] * LOG2PI + logdet + quad), (A, g, sol, mu)

    def _h(self, R, LA, omega, s_om, c, S):
        return self.conditional(R, LA, omega, c, S)[0] - 0.5 * omega ** 2 / s_om ** 2

    def _find_modes(self, R, LA, s_om, c, S):
        """Posterior mode and curvature scale of omega per person (damped Newton, numerical derivatives)."""
        m = self.mode.copy()
        d = 1e-4 * min(1.0, s_om)
        for _ in range(50):
            h = self._h(R, LA, np.column_stack([m - d, m, m + d]), s_om, c, S)
            g1 = (h[:, 2] - h[:, 0]) / (2 * d)
            g2 = np.minimum((h[:, 2] - 2 * h[:, 1] + h[:, 0]) / d ** 2, -1.0 / (4 * s_om ** 2))
            step = np.clip(-g1 / g2, -1.0, 1.0)
            m = m + step
            if np.max(np.abs(step)) < 1e-8:
                break
        h = self._h(R, LA, np.column_stack([m - d, m, m + d]), s_om, c, S)
        g2 = np.minimum((h[:, 2] - 2 * h[:, 1] + h[:, 0]) / d ** 2, -1.0 / (4 * s_om ** 2))
        self.mode = m
        return m, 1.0 / np.sqrt(-g2)

    def nodes(self, theta):
        """Adaptive quadrature nodes (G x K), their log weights, and the log integrand there."""
        R, LA, s_om, c, S = self._pieces(theta)
        if not self.random_scale:
            om = np.zeros((self.P.shape[0], 1))
            return om, np.zeros_like(om), self.conditional(R, LA, om, c, S)[0]
        m, s = self._find_modes(R, LA, s_om, c, S)
        om = m[:, None] + np.sqrt(2.0) * s[:, None] * self.x[None, :]
        logw = (np.log(self.w) + self.x ** 2)[None, :] + np.log(np.sqrt(2.0) * s)[:, None]
        h = self._h(R, LA, om, s_om, c, S) - 0.5 * np.log(2 * np.pi * s_om ** 2)
        return om, logw, h

    def person_loglik(self, theta) -> np.ndarray:
        om, logw, h = self.nodes(theta)
        return logsumexp(logw + h, axis=1)

    def negll(self, theta) -> float:
        v = -float(self.person_loglik(theta).sum())
        return v if np.isfinite(v) else 1e300

    def empirical_bayes(self, theta) -> dict:
        """Posterior means and SDs of omega_i and of the location effects u_i."""
        om, logw, h = self.nodes(theta)
        lw = logw + h
        pk = np.exp(lw - logsumexp(lw, axis=1, keepdims=True))
        R, LA, s_om, c, S = self._pieces(theta)
        _, (A, g, sol, mu) = self.conditional(R, LA, om, c, S)
        um = mu + sol                                                   # E[u | omega_k, y]
        S_post = np.linalg.solve(A, np.broadcast_to(S, A.shape))       # Var[u | omega_k, y]
        u = np.einsum("gk,gkq->gq", pk, um)
        uvar = np.einsum("gk,gkqq->gq", pk, S_post) + np.einsum("gk,gkq->gq", pk, (um - u[:, None, :]) ** 2)
        w = (pk * om).sum(1)
        wsd = np.sqrt(np.maximum((pk * (om - w[:, None]) ** 2).sum(1), 0.0))
        return {"omega": w, "omega_sd": wsd, "u": u, "u_sd": np.sqrt(np.maximum(uvar, 0.0))}


@dataclass
class MELSFit:
    """A fitted mixed-effects location-scale model.

    Attributes
    ----------
    coefficients : DataFrame
        submodel ('mean' or 'scale'), term, estimate, se, t, df, p (df by the
        between-within rule of the module docstring). Scale estimates are on
        the log-variance scale.
    random : DataFrame
        parameter (``sd(omega)``, ``sd(intercept)``, ``sd(<slope>)``,
        ``corr(...)``), estimate, se, lo, hi (95%; SDs on the log scale,
        correlations on Fisher's z).
    persons : DataFrame
        subject, n_obs, empirical-Bayes ``omega`` (log-variance deviation)
        and its posterior SD, ``location`` (and ``slope``) deviations, and
        ``residual_sd``: the person's model-implied residual SD at their own
        mix of scale covariates, ``exp((mean_i(w'a) + omega_i) / 2)``.
    """
    coefficients: pd.DataFrame
    random: pd.DataFrame
    persons: pd.DataFrame
    loglik: float
    n_obs: int
    n_groups: int
    converged: bool
    random_scale: bool
    mean_terms: list[str]
    scale_terms: list[str]
    slope: str | None
    theta: np.ndarray
    cov: np.ndarray
    method: str = "ml"
    n_random: int = 0
    notes: list[str] = field(default_factory=list)
    _data: tuple | None = field(default=None, repr=False)

    def coef(self, submodel: Literal["mean", "scale"], term: str) -> pd.Series:
        c = self.coefficients[self.coefficients["submodel"] == submodel].set_index("term")
        if term not in c.index:
            raise KeyError(f"The {submodel} model has no term {term!r}; terms: {list(c.index)}.")
        return c.loc[term]

    def sd_omega(self) -> float:
        """Between-person SD of the log within-person variance (0 without a random scale)."""
        return float(self.random.set_index("parameter")["estimate"].get("sd(omega)", 0.0))

    def random_scale_test(self) -> dict:
        """Do people differ in volatility? LR of this fit against the same model without omega.

        The null ``sd(omega) = 0`` lies on the boundary, so the p value is from
        the chi-bar-square mixture (:func:`chi_bar_square_p`).
        """
        if not self.random_scale or self._data is None:
            raise ValueError("This fit has no random scale to test.")
        d, y, group = self._data
        null = fit_mels(d, y, self.mean_terms, self.scale_terms, group=group, slope=self.slope, random_scale=False)
        lr = 2 * (self.loglik - null.loglik)
        k = 1 + (2 if self.slope else 1)
        return {"lr": float(lr), "df_mixture": (k - 1, k), "p": chi_bar_square_p(lr, k)}


def _start(panel: _Panel, random_scale: bool, q: int) -> np.ndarray:
    y, X, W = panel.y, panel.X, panel.W
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    r = y - X @ b
    pm = pd.Series(r).groupby(panel.codes).transform("mean").to_numpy()
    rw = r - pm
    a = np.linalg.lstsq(W, np.log(rw ** 2 + 1e-12 * np.var(y) + 1e-300) + 1.27, rcond=None)[0]
    lv = pd.Series(np.log(rw ** 2 + 1e-300)).groupby(panel.codes).mean()
    s_om = float(np.clip(np.nan_to_num(lv.std()) * 0.5, 0.1, 2.0))
    s_u = float(max(np.std(pd.Series(r).groupby(panel.codes).mean()), 0.1 * np.std(r) + 1e-8))
    k = q + int(random_scale)
    L = np.eye(k) * s_u
    if random_scale:
        L[0, 0] = s_om
    for j in range(1 + int(random_scale), k):
        L[j, j] = 0.1 * s_u
    L[np.diag_indices(k)] = np.log(np.diag(L))
    return np.concatenate([b, a, L[np.tril_indices(k)]])


def fit_mels(data: pd.DataFrame, y: str, mean: Sequence[str] = (), scale: Sequence[str] = (), *, group: str,
             slope: str | None = None, random_scale: bool = True, n_quad: int = 11) -> MELSFit:
    """Fit a mixed-effects location-scale model by maximum likelihood.

    ``y ~ 1 + mean + (1 [+ slope] | group)`` with ``log var(e) ~ 1 + scale +
    omega_group``, ``(omega, u)`` jointly normal (module docstring).

    Parameters
    ----------
    data : DataFrame
        Long table, one row per session; rows with a non-finite value in any
        used column are dropped.
    mean, scale : sequence of str
        Columns of the location and of the log-variance model (both with an
        intercept). A person-level column (constant within person, a trait)
        in ``scale`` asks whether that trait predicts volatility.
    slope : str, optional
        A ``mean`` column that also gets a random slope by person.
    random_scale : bool
        ``False`` drops omega: a linear mixed model with heteroscedastic
        residuals (no quadrature), the null model of
        :meth:`MELSFit.random_scale_test`.
    n_quad : int
        Adaptive Gauss-Hermite nodes for omega (1 = Laplace).

    Notes
    -----
    Assumes normal residuals, independent given the random effects, a common
    effect of every scale term across people, and normal (omega, u). Full ML
    biases the random-effect SDs down with few people; the between-within df
    is the small-sample allowance for the fixed effects (validated in E14).
    """
    mean, scale = list(mean), list(scale)
    if slope is not None and slope not in mean:
        raise ValueError(f"The random slope {slope!r} must also be a mean term.")
    d = _complete(data, y, [*mean, *scale], extra=[group])
    X, xn = _design(d, mean)
    W, wn = _design(d, scale)
    _check_rank(X, xn, "mean")
    _check_rank(W, wn, "scale")
    g = d[group].astype(str).to_numpy()
    G = np.unique(g).size
    if G < 2:
        raise ValueError("A mixed location-scale model needs at least two people; use fit_heteroscedastic.")
    Z = np.column_stack([np.ones(len(d))] + ([d[slope].to_numpy(float)] if slope else []))
    panel = _Panel(d[y].to_numpy(float), X, W, Z, g)
    model = _MELS(panel, random_scale, n_quad)
    theta0 = _start(panel, random_scale, Z.shape[1])
    p, r = X.shape[1], W.shape[1]
    lo_sd = np.log(1e-4 * max(np.std(panel.y), 1e-12))
    bounds = [(None, None)] * (p + r)
    k = model.k
    for i, j in zip(*np.tril_indices(k)):
        bounds.append((max(lo_sd, np.log(1e-3)) if (i == j == 0 and random_scale) else lo_sd, None) if i == j
                      else (None, None))
    res = optimize.minimize(model.negll, theta0, jac=lambda t: _gradient(model.negll, t), method="L-BFGS-B",
                            bounds=bounds, options={"maxiter": 1000, "ftol": 1e-12, "gtol": 1e-6})
    theta = res.x
    at_bound = _at_boundary(model, theta, bounds, float(np.std(panel.y)))
    cov, cov_note = _covariance(_hessian(model.negll, theta), at_bound, p + r)
    se = np.sqrt(np.diag(cov))
    df_x = _between_within_df(X, g, xn)
    if slope:
        df_x[xn.index(slope)] = max(G - 1, 1)
    df_w = _between_within_df(W, g, wn)
    coef = pd.concat([_coef_table("mean", xn, theta[:p], se[:p], df_x),
                      _coef_table("scale", wn, theta[p:p + r], se[p:p + r], df_w)], ignore_index=True)
    names = (["omega"] if random_scale else []) + ["intercept"] + ([slope] if slope else [])
    random = _random_table(model, theta, cov, names)
    eb = model.empirical_bayes(theta)
    lin = pd.Series(W @ theta[p:p + r]).groupby(panel.codes).mean().to_numpy()
    persons = pd.DataFrame({"subject": panel.labels.astype(str), "n_obs": panel.n_i.astype(int),
                            "omega": eb["omega"], "omega_sd": eb["omega_sd"],
                            "location": eb["u"][:, 0], "location_sd": eb["u_sd"][:, 0]})
    if slope:
        persons["slope"], persons["slope_sd"] = eb["u"][:, 1], eb["u_sd"][:, 1]
    persons["residual_sd"] = np.exp(0.5 * (lin + eb["omega"]))
    notes = [cov_note] if cov_note else []
    if G < MIN_PEOPLE_CORRELATION and model.k > 1:
        notes.append(f"with fewer than {MIN_PEOPLE_CORRELATION} people the random-effect correlations are poorly "
                     "determined and biased away from zero (validation E14); read them as descriptive")
    if at_bound.any():
        notes.append("a random-effect SD (or a conditional SD, i.e. a correlation at +-1) is on its boundary; "
                     "it is held there for the standard errors, and its own interval is not meaningful")
    grad = _gradient(model.negll, theta)
    free = ~at_bound
    converged = bool(res.success or np.max(np.abs(grad[free]), initial=0.0) < 1e-3)
    if not converged:
        notes.append("the optimiser did not converge")
    return MELSFit(coef, random, persons, -float(res.fun), len(d), G, converged, random_scale, mean, scale, slope,
                   theta, cov, "ml", model.n_chol, notes, (d, y, group))


def _at_boundary(model: _MELS, theta: np.ndarray, bounds: list, sd_y: float) -> np.ndarray:
    """Log-SD parameters of the Cholesky factor that sit at (or numerically at) zero.

    A Cholesky diagonal below 1e-3 of its natural scale (1 for omega, sd(y)
    for location effects) means a variance of zero or a correlation of +-1:
    the likelihood is flat there and the observed information is singular.
    """
    out = np.zeros(theta.size, bool)
    off = model.p + model.r
    for j, (i, k) in enumerate(zip(*np.tril_indices(model.k))):
        if i != k:
            continue
        scale = 1.0 if (i == 0 and model.random_scale) else max(sd_y, 1e-12)
        lo = bounds[off + j][0]
        out[off + j] = theta[off + j] < np.log(1e-3 * scale) or (lo is not None and theta[off + j] <= lo + 1e-6)
    return out


def _covariance(H: np.ndarray, fixed: np.ndarray, n_fixed_effects: int) -> tuple[np.ndarray, str]:
    """Inverse observed information over the free parameters (boundary ones held fixed).

    If even that is not positive definite, the fixed effects get the inverse
    of their own block: standard errors conditional on the estimated
    random-effect parameters, which are somewhat too small, and a note says so.
    """
    H = 0.5 * (H + H.T)
    cov = np.full_like(H, np.nan)
    free = np.flatnonzero(~fixed)
    sub = _inverse(H[np.ix_(free, free)])
    if np.all(np.isfinite(sub)):
        cov[np.ix_(free, free)] = sub
        return cov, ""
    fe = np.arange(n_fixed_effects)
    sub = _inverse(H[np.ix_(fe, fe)])
    cov[np.ix_(fe, fe)] = sub
    note = ("the observed information is singular; fixed-effect SEs are conditional on the random-effect "
            "estimates (somewhat too small)")
    return cov, note if np.all(np.isfinite(sub)) else "the observed information is singular; SEs are NaN"


def _random_table(model: _MELS, theta: np.ndarray, cov: np.ndarray, names: list[str]) -> pd.DataFrame:
    """SDs and correlations of the random effects with delta-method SEs (log SD, Fisher z) and 95% CIs."""
    k = model.k

    def transformed(t: np.ndarray) -> np.ndarray:
        Sg = model.sigma(t)
        sd = np.sqrt(np.diag(Sg))
        iu = np.triu_indices(k, 1)
        corr = (Sg / np.outer(sd, sd))[iu]
        return np.concatenate([np.log(sd), np.arctanh(np.clip(corr, -0.999999, 0.999999))])

    v = transformed(theta)
    J = np.column_stack([(transformed(theta + e) - transformed(theta - e)) / (2 * 1e-6)
                         for e in np.eye(theta.size) * 1e-6])
    known = np.isfinite(np.diag(cov))
    c0 = np.where(np.isfinite(cov), cov, 0.0)
    se = np.sqrt(np.maximum(np.diag(J @ c0 @ J.T), 0.0))
    se[(np.abs(J[:, ~known]) > 1e-8).any(axis=1)] = np.nan       # depends on a parameter held on its boundary
    z = stats.norm.ppf(0.975)
    rows = []
    for i in range(k):
        rows.append([f"sd({names[i]})", np.exp(v[i]), np.exp(v[i]) * se[i], np.exp(v[i] - z * se[i]),
                     np.exp(v[i] + z * se[i])])
    for j, (a, b) in enumerate(zip(*np.triu_indices(k, 1))):
        f, s = v[k + j], se[k + j]
        rows.append([f"corr({names[a]},{names[b]})", np.tanh(f), (1 - np.tanh(f) ** 2) * s, np.tanh(f - z * s),
                     np.tanh(f + z * s)])
    return pd.DataFrame(rows, columns=["parameter", "estimate", "se", "lo", "hi"])


# ---- the Study-level analysis --------------------------------------------------------------------------

@dataclass
class LocationScale:
    """Location-scale analysis of one feature of a Study.

    Attributes
    ----------
    coefficients : DataFrame
        submodel, term, estimate, se, t, df, p of the fitted model: the MELS
        when ``kind == 'mels'``; with ``kind == 'per_person'`` the two-stage
        estimates (mean over people of each person's own coefficient, t test
        on ``G - 1`` df), or the one person's own fit.
    random : DataFrame
        Random-effect SDs and correlations (MELS only).
    persons : DataFrame
        One row per person: empirical-Bayes location and scale (MELS), or the
        person's own fitted scale intercept (per-person).
    per_person : DataFrame
        Every person's own heteroscedastic fit (subject, submodel, term,
        estimate, se, df, p) for the within-person terms.
    two_stage : DataFrame
        Summary-statistics test of each within-person term across people:
        mean of the per-person estimates, its SE, ``G - 1`` df, p. Valid when
        effects differ between people; empty with fewer than 2 people.
    random_scale_test : dict
        LR test of ``sd(omega) = 0`` (MELS only).
    """
    coefficients: pd.DataFrame
    random: pd.DataFrame
    persons: pd.DataFrame
    per_person: pd.DataFrame
    two_stage: pd.DataFrame
    kind: str
    note: str
    random_scale_test: dict = field(default_factory=dict)
    fit: MELSFit | None = None


def location_scale(study: Study, y: str, *, mean: Sequence[str] = ("treated",), scale: Sequence[str] = ("treated",),
                   random_slope: str | None = None, random_scale: bool | None = None,
                   baseline: str | Sequence[str] = "baseline", treatment: str | Sequence[str] = "treatment",
                   time: TimeAxis = "order", task: str | None = None, n_quad: int = 11,
                   test_random_scale: bool = True, override: bool = False) -> LocationScale:
    """Does treatment (or time, or a trait) change how much people fluctuate on feature ``y``?

    Parameters
    ----------
    y : str
        One feature (``"modality:measure"`` or an unambiguous measure name).
    mean, scale : sequence of str
        Terms of the location and of the log-variance model. Each is one of
        ``"treated"`` (1 in a ``treatment`` phase, 0 in a ``baseline`` phase;
        sessions in other phases are dropped when it is used), ``"time"``
        (sessions or days since the person's first session, see ``time``),
        another feature (a session-level covariate) or a numeric column of
        ``study.participants`` (a person-level trait; it can only enter the
        MELS, since it is constant within a person).
    random_slope : str, optional
        A mean term with a random slope by person (MELS only).
    random_scale : bool, optional
        ``None`` fits the MELS when the design allows (``location_scale_random_scale``:
        at least ``MIN_PEOPLE_RANDOM_SCALE`` people with ``MIN_SESSIONS``
        sessions) and otherwise per-person fits with a note. ``True`` with
        fewer people raises :class:`~precisionwear.design.DesignError` unless
        ``override=True``; ``False`` always fits per person.
    test_random_scale : bool
        Also fit the model without omega and test ``sd(omega) = 0``.

    Returns
    -------
    LocationScale

    Notes
    -----
    When every treatment session follows every baseline session, a change in
    variance between phases is also a change in variance over time (a
    habituating device, a settling routine). Put ``"time"`` in ``scale`` too,
    and prefer staggered or reversal designs, before reading ``treated`` on the
    scale as a treatment effect.
    """
    label = resolve_features(study, y)
    if len(label) != 1:
        raise ValueError("location_scale analyses one feature at a time.")
    label = label[0]
    T, _ = gated_table(study, label, "location_scale", task=task, override=override)
    T = _add_terms(study, T, sorted(set(mean) | set(scale)), baseline, treatment, time, task)
    T = _complete(T, "value", list(dict.fromkeys([*mean, *scale])), extra=["subject", "session", "order", "phase",
                                                                              "arm"])
    shape = DataShape.from_table(T)
    require(study, "location_scale", shape=shape, override=override)
    ok = check(study, "location_scale_random_scale", shape=shape)
    if random_scale is None:
        use_mels = bool(ok)
    elif random_scale:
        if not ok and not override:
            raise DesignError(ok.reason)
        use_mels = True
        if not ok:
            require(study, "location_scale_random_scale", shape=shape, override=True)
    else:
        use_mels = False
    G = T["subject"].nunique()
    if use_mels and G < 2:
        raise DesignError("A random scale needs at least two people.")
    within_mean = [c for c in mean if _varies_within(T, c)]
    within_scale = [c for c in scale if _varies_within(T, c)]
    per_person = _per_person(T, within_mean, within_scale)
    two_stage = _two_stage(per_person)
    if use_mels:
        fit = fit_mels(T, "value", mean, scale, group="subject", slope=random_slope, n_quad=n_quad)
        rs = fit.random_scale_test() if test_random_scale else {}
        persons = fit.persons
        note = (f"MELS of {label}: {fit.n_groups} people, {fit.n_obs} sessions; sd(omega) = {fit.sd_omega():.3g} "
                "(between-person SD of the log within-person variance).")
        if fit.notes:
            note += " " + "; ".join(fit.notes) + "."
        return LocationScale(fit.coefficients, fit.random, persons, per_person, two_stage, "mels", note, rs, fit)
    dropped = sorted((set(mean) - set(within_mean)) | (set(scale) - set(within_scale)))
    why = (ok.reason if not ok else "random_scale=False")
    note = f"per-person heteroscedastic fits of {label} ({G} people; no random scale: {why})."
    if dropped:
        note += f" Person-level terms {dropped} need the MELS and were left out."
    if G == 1:
        coef = per_person.drop(columns="subject")
    else:
        coef = two_stage.rename(columns={"n_people": "n"})
        note += " Coefficients are two-stage: the mean of the people's own estimates, t test on G - 1 df."
    persons = (per_person[(per_person["submodel"] == "scale") & (per_person["term"] == "intercept")]
               [["subject", "estimate", "se"]].rename(columns={"estimate": "log_var", "se": "log_var_se"})
               .reset_index(drop=True))
    return LocationScale(coef, pd.DataFrame(), persons, per_person, two_stage, "per_person", note)


def _varies_within(T: pd.DataFrame, col: str) -> bool:
    return bool((T.groupby("subject")[col].agg(lambda c: np.ptp(c.to_numpy(float))) > 0).any())


def _add_terms(study: Study, T: pd.DataFrame, terms: list[str], baseline, treatment, time: TimeAxis,
               task: str | None) -> pd.DataFrame:
    """Columns for every named term (see :func:`location_scale`)."""
    T = T.copy()
    base = (baseline,) if isinstance(baseline, str) else tuple(baseline)
    trt = (treatment,) if isinstance(treatment, str) else tuple(treatment)
    features = []
    for term in terms:
        if term == "treated":
            ph = T["phase"].astype(str)
            if not ph.isin(trt).any() or not ph.isin(base).any():
                raise ValueError(f"'treated' needs sessions in both {base} and {trt} phases; found "
                                 f"{sorted(ph.unique())}.")
            T = T[ph.isin(base + trt)].copy()
            T["treated"] = T["phase"].astype(str).isin(trt).astype(float)
        elif term == "time":
            T["time"] = time_axis(T, time).to_numpy(float)
        elif term in study.participants.columns and term not in ("subject", "group"):
            vals = pd.to_numeric(study.participants.drop_duplicates("subject").set_index("subject")[term],
                                 errors="coerce")
            T[term] = T["subject"].map(vals).to_numpy(float)
        else:
            features.append(term)
    if features:
        W = feature_wide(study, features, task=task)
        labels = resolve_features(study, features)
        W = W[["subject", "session", *labels]].rename(columns=dict(zip(labels, features)))
        T = T.merge(W, on=["subject", "session"], how="left")
    return T.reset_index(drop=True)


def _per_person(T: pd.DataFrame, mean: list[str], scale: list[str]) -> pd.DataFrame:
    """Each person's own heteroscedastic fit (REML), for the terms that vary within that person."""
    rows = []
    for sb, g in T.groupby("subject", sort=True):
        m = [c for c in mean if np.ptp(g[c].to_numpy(float)) > 0]
        s = [c for c in scale if np.ptp(g[c].to_numpy(float)) > 0]
        try:
            f = fit_heteroscedastic(g, "value", m, s)
        except (ValueError, np.linalg.LinAlgError):
            continue
        rows.append(f.coefficients.assign(subject=sb, n_obs=f.n_obs))
    if not rows:
        return pd.DataFrame(columns=["subject", *COEF_COLUMNS, "n_obs"])
    out = pd.concat(rows, ignore_index=True)
    return out[["subject", *COEF_COLUMNS, "n_obs"]]


def _two_stage(per_person: pd.DataFrame) -> pd.DataFrame:
    """Summary-statistics test across people of each per-person coefficient (``G - 1`` df)."""
    rows = []
    for (sub, term), g in per_person.groupby(["submodel", "term"], sort=False):
        e = g["estimate"].to_numpy(float)
        e = e[np.isfinite(e)]
        if e.size < 2:
            continue
        se = e.std(ddof=1) / np.sqrt(e.size)
        t = e.mean() / se if se > 0 else np.nan
        rows.append([sub, term, e.mean(), se, t, float(e.size - 1), 2 * stats.t.sf(abs(t), e.size - 1), e.size])
    return pd.DataFrame(rows, columns=[*COEF_COLUMNS, "n_people"])
