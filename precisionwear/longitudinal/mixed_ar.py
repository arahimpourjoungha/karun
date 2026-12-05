"""Mixed models whose residuals are autocorrelated in time, for unequally spaced sessions.

The mixed models elsewhere in the package assume that, once a person's
random intercept (and slope) is removed, what is left of each session is
independent of the session before. Dense-sampled data rarely behave so: a
person's state carries over from one session to the next (sleep debt, a
week of stress, a slowly drifting device), and the carry-over is stronger
when sessions are a day apart than when they are a fortnight apart. Ignoring
it leaves the point estimates unbiased but makes the standard error of any
effect that changes slowly within a person (a phase, a time trend, a slowly
varying predictor) too small, so its p value is too small (Ma, Mermelstein
& Hedeker 2020 show this for intensive longitudinal data).

This module fits

    y_i = X_i b + Z_i u_i + e_i,   u_i ~ N(0, Psi),   e_i ~ N(0, sigma^2 R_i(rho))

per subject i, with one of three residual correlation structures:

``"iid"``
    ``R_i = I``: the usual assumption, fitted here by the same likelihood so
    that it can be compared with the others.
``"ar1"``
    ``corr(e_j, e_k) = rho^|j - k|`` with j, k the *positions* of the
    observations in the person's time order: consecutive observed sessions
    are one step apart whatever the gap between them (the discrete AR(1) of
    ``nlme::corAR1`` on a session index). ``-1 < rho < 1``.
``"car1"``
    ``corr(e_j, e_k) = rho^|t_j - t_k|`` on a real time axis: the
    continuous-time AR(1) (Jones 1993; ``nlme::corCAR1``, Pinheiro & Bates
    2000, section 5.3.1), whose correlation decays with the elapsed time, so a
    long gap correctly carries little memory. ``rho`` is the correlation at
    one unit of time (one session on the order axis, one day on the start
    axis), ``0 <= rho < 1``.

Estimation is by REML (or ML) with the fixed effects and ``sigma^2``
profiled out (Harville 1977), so only the relative random-effect Cholesky
factor and ``rho`` are optimised; the per-subject covariance matrices are
formed densely, which is cheap at the hundred-odd sessions a person has.
Under REML the likelihoods of models with the same fixed effects but
different covariance structures are comparable, which is what
:func:`lr_test` uses.

What a fitted ``rho`` can and cannot say: it is the serial dependence left
after the random effects, at the time scale of the sampling. With few
sessions per person it is biased towards zero (REML reduces but does not
remove this), and it is partly exchangeable with the random-intercept
variance: a correlation that decays very slowly looks like a person effect.
It is a nuisance parameter that protects the inference on the fixed
effects, not a measurement of a person's inertia (for that, see
:mod:`precisionwear.dynamics`).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import stats
from scipy.linalg import cho_factor, cho_solve, cholesky, solve_triangular
from scipy.optimize import minimize

Residual = Literal["iid", "ar1", "car1"]
RESIDUALS: tuple[str, ...] = ("iid", "ar1", "car1")

_MAX_THETA = 1e3
_RHO_BOUNDS = {"ar1": (-0.99, 0.99), "car1": (0.0, 0.99)}
_RHO_STARTS = (0.2, 0.6)


@dataclass
class ArMixedFit:
    """A fitted mixed model with (possibly) autocorrelated residuals.

    Attributes
    ----------
    beta, cov_beta, se, tstat : ndarray
        Fixed effects (GLS at the estimated covariance), their covariance,
        standard errors and Wald t statistics. The covariance treats the
        variance parameters as known, as REML Wald tests conventionally do.
    sigma2 : float
        Residual (innovation-scale) variance: the variance of one residual.
    psi : ndarray
        Covariance of a subject's random effects, ``(q, q)``; empty for q = 0.
    rho : float
        Residual autocorrelation at one step (``ar1``) or one unit of time
        (``car1``); 0 for ``iid``.
    loglik : float
        Maximised (restricted) log-likelihood.
    aic, bic : float
        Counting the fixed effects, the random-effect covariance parameters,
        ``sigma^2`` and ``rho`` when estimated; BIC uses ``n - p``
        observations under REML.
    """
    beta: np.ndarray
    cov_beta: np.ndarray
    se: np.ndarray
    tstat: np.ndarray
    sigma2: float
    psi: np.ndarray
    rho: float
    loglik: float
    aic: float
    bic: float
    n_params: int
    n_obs: int
    n_groups: int
    residual: str
    method: str
    converged: bool


def check_residual(residual: str) -> str:
    """``residual`` itself when it is a known structure; ValueError otherwise."""
    if residual not in RESIDUALS:
        raise ValueError(f"residual must be one of {RESIDUALS}, not {residual!r}.")
    return residual


def lag_matrix(t: np.ndarray, residual: Residual) -> np.ndarray:
    """Pairwise lags ``|t_j - t_k|`` in the units the residual structure uses.

    ``ar1`` replaces times by their rank (positions 0, 1, 2, ... in time
    order); ``car1`` keeps the times. Tied times are refused: two residuals
    at the same instant would be perfectly correlated and the covariance
    singular.
    """
    t = np.asarray(t, float)
    if np.unique(t).size < t.size:
        raise ValueError("Two observations of one subject share a time; a serial correlation needs distinct times.")
    if residual == "ar1":
        t = np.argsort(np.argsort(t)).astype(float)
    return np.abs(t[:, None] - t[None, :])


def correlation(lags: np.ndarray, rho: float, residual: Residual) -> np.ndarray:
    """Residual correlation matrix ``rho^lag`` (the identity for ``iid``)."""
    if residual == "iid" or rho == 0.0:
        return np.eye(lags.shape[0])
    if residual == "ar1" and rho < 0:
        return np.sign(rho) ** lags * np.abs(rho) ** lags
    return rho ** lags


@dataclass
class _Block:
    X: np.ndarray
    y: np.ndarray
    Z: np.ndarray
    lags: np.ndarray


def fit_mixed_ar(y, X, groups, *, Z=None, time=None, residual: Residual = "car1",
                 method: Literal["reml", "ml"] = "reml", rho: float | None = None) -> ArMixedFit:
    """Fit ``y = X b + Z u + e`` with subject random effects and AR/CAR(1) residuals.

    Parameters
    ----------
    y : (n,) array
    X : (n, p) array
        Fixed-effect design, full column rank.
    groups : (n,) array
        Subject labels. Random effects and residual correlation are both
        within subject; subjects are independent.
    Z : (n, q) array, optional
        Per-row random-effect covariates, the same for every subject (e.g. a
        column of ones for a random intercept, plus a slope variable). The
        q x q covariance is unstructured. ``None`` or q = 0 fits no random
        effects (generalised least squares with serially correlated errors).
    time : (n,) array, optional
        Time of each observation (needed for ``ar1`` and ``car1``; only its
        order matters for ``ar1``).
    residual : {'iid', 'ar1', 'car1'}
    method : {'reml', 'ml'}
    rho : float, optional
        Fix the autocorrelation at this value instead of estimating it.

    Returns
    -------
    ArMixedFit
    """
    check_residual(residual)
    y, X = np.asarray(y, float), np.asarray(X, float)
    n, p = X.shape
    Z = np.zeros((n, 0)) if Z is None else np.asarray(Z, float).reshape(n, -1)
    q = Z.shape[1]
    if residual != "iid" and time is None:
        raise ValueError(f"residual={residual!r} needs the time of every observation.")
    tt = np.zeros(n) if time is None else np.asarray(time, float)
    reml = method.lower() == "reml"
    codes = np.unique(np.asarray(groups), return_inverse=True)[1]
    blocks = []
    for g in range(codes.max() + 1):
        i = np.flatnonzero(codes == g)
        lags = lag_matrix(tt[i], residual) if residual != "iid" else np.zeros((i.size, i.size))
        blocks.append(_Block(X[i], y[i], Z[i], lags))
    tri = np.tril_indices(q)
    on_diag = tri[0] == tri[1]
    estimate_rho = residual != "iid" and rho is None
    rho_fixed = 0.0 if residual == "iid" else rho

    def unpack(par):
        L = np.zeros((q, q))
        L[tri] = par[:on_diag.size]
        r = par[-1] if estimate_rho else rho_fixed
        return L @ L.T, float(r)

    def profile(par):
        D, r = unpack(par)
        XtX, Xty, yty, logdet = np.zeros((p, p)), np.zeros(p), 0.0, 0.0
        for b in blocks:
            V = correlation(b.lags, r, residual) + b.Z @ D @ b.Z.T
            C = cholesky(V, lower=True)
            Xw = solve_triangular(C, b.X, lower=True)
            yw = solve_triangular(C, b.y, lower=True)
            XtX += Xw.T @ Xw
            Xty += Xw.T @ yw
            yty += yw @ yw
            logdet += 2 * np.sum(np.log(np.diag(C)))
        cf = cho_factor(XtX)
        beta = cho_solve(cf, Xty)
        r2 = max(yty - beta @ Xty, 1e-300)
        n_eff = n - p if reml else n
        ll = -n_eff / 2 * (1 + np.log(2 * np.pi * r2 / n_eff)) - logdet / 2
        if reml:
            ll -= np.sum(np.log(np.diag(cf[0])))
        return ll, beta, cf, r2 / n_eff

    def objective(par):
        try:
            return -profile(par)[0]
        except np.linalg.LinAlgError:
            return np.inf

    bounds = [(0.0, _MAX_THETA) if d else (-_MAX_THETA, _MAX_THETA) for d in on_diag]
    theta0 = on_diag.astype(float) * 0.5
    starts = [theta0]
    if estimate_rho:
        lo, hi = _RHO_BOUNDS[residual]
        bounds.append((lo, hi))
        starts = [np.append(theta0, r0) for r0 in _RHO_STARTS]
    if bounds:
        runs = [minimize(objective, s, method="L-BFGS-B", bounds=bounds,
                         options=dict(eps=1e-6, ftol=1e-12, gtol=1e-8, maxiter=1000)) for s in starts]
        best = min(runs, key=lambda r: r.fun)
        # A start that stopped on a line-search failure at the same optimum another start reached
        # cleanly has converged too.
        par = best.x
        converged = np.isfinite(best.fun) and any(r.success and r.fun <= best.fun + 1e-6 for r in runs)
    else:
        par, converged = np.zeros(0), True
    ll, beta, cf, sigma2 = profile(par)
    D, r = unpack(par)
    cov_beta = sigma2 * cho_solve(cf, np.eye(p))
    se = np.sqrt(np.diag(cov_beta))
    k = p + on_diag.size + 1 + int(estimate_rho)
    n_eff = n - p if reml else n
    return ArMixedFit(beta=beta, cov_beta=cov_beta, se=se, tstat=beta / se, sigma2=float(sigma2),
                      psi=sigma2 * D, rho=r, loglik=float(ll), aic=float(-2 * ll + 2 * k),
                      bic=float(-2 * ll + k * np.log(n_eff)), n_params=k, n_obs=n, n_groups=len(blocks),
                      residual=residual, method=method.lower(), converged=converged)


def lr_test(alternative: ArMixedFit, null: ArMixedFit) -> dict:
    """Likelihood-ratio test of a serially correlated residual against independent residuals.

    Both fits must share the data, the fixed effects and the estimation
    method (REML likelihoods are comparable only with identical fixed
    effects). For ``car1`` the null value ``rho = 0`` is on the boundary of
    the parameter space, so the statistic is referred to the 50:50 mixture
    of chi-square(0) and chi-square(1) (Self & Liang 1987), which halves the
    chi-square(1) p value; ``ar1`` allows negative ``rho`` and uses
    chi-square(1).

    Returns
    -------
    dict
        statistic, df, p, loglik_null, loglik_alternative, aic_null,
        aic_alternative.
    """
    if (alternative.n_obs, alternative.method) != (null.n_obs, null.method):
        raise ValueError("The two fits differ in data or estimation method and cannot be compared.")
    df = alternative.n_params - null.n_params
    stat = max(2 * (alternative.loglik - null.loglik), 0.0)
    p = float(stats.chi2.sf(stat, df)) if df > 0 else np.nan
    if alternative.residual == "car1" and df == 1:
        p = 0.5 * p if stat > 0 else 1.0
    return dict(statistic=float(stat), df=int(df), p=p, loglik_null=null.loglik,
                loglik_alternative=alternative.loglik, aic_null=null.aic, aic_alternative=alternative.aic)
