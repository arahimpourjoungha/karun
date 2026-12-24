"""Person-specific vector autoregression on short, gappy series.

A VAR(p) for one person writes the K variables at step t as

    y_t = c + A_1 y_{t-1} + ... + A_p y_{t-p} + e_t,   e_t ~ (0, Sigma),

and yields two networks: the *temporal* network ``A_l[i, j]`` (variable j at
t-l predicting variable i at t, controlling for everything else at t-l) and the
*contemporaneous* network, the partial correlations of the innovations
``e_t`` (what moves together within a step after the lagged structure is
removed).

What this does and does not mean with dense-sampling data. With 15-60
time points per person and K = 3-5 variables a VAR(1) already has K(K+1)
parameters estimated from at most T-1 lagged pairs. Least-squares
autoregressive coefficients are biased towards zero by roughly (1+3a)/T
(Kendall/Hurwicz bias), analytic standard errors assume many more pairs per
parameter than exist, and cross-lagged effects are confounded by any
unmodelled common cause or trend. Fits warn when the pairs-per-parameter ratio
is low; the bootstrap here propagates that uncertainty into confidence
intervals rather than hiding it, and :func:`granger_tests` offers a
circular-shift surrogate null that keeps each series' autocorrelation.
A "Granger-causal" edge is a statement about prediction in this model,
not about intervention.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from scipy import stats
from wnirs.analysis import fdr_bh

from ._common import (DynamicsError, InsufficientDataError, SmallSampleWarning, UnstableVARWarning,
                      lagged_design, partial_correlation, spectral_radius)
from .prepare import PersonSeries

Penalty = Literal["ridge", "lasso"] | None


@dataclass
class VARFit:
    """A fitted person-specific VAR(p).

    Attributes
    ----------
    coefs : ndarray, shape (p, K, K)
        ``coefs[l-1][i, j]``: effect of variable j at lag l on variable i.
    intercept : ndarray, shape (K,)
    sigma : ndarray, shape (K, K)
        Innovation covariance, residual sums of squares over ``df_resid``.
    se : ndarray, shape (p, K, K)
        OLS standard errors; NaN for penalised fits, whose sampling
        distribution is not the OLS one (use :func:`bootstrap_var`).
    rows : ndarray of int
        Grid steps whose outcomes entered the fit (lag-respecting pairs).
    values : ndarray, shape (T, K)
        The grid the model was fitted to, kept for surrogates and bootstraps.
    """
    subject: str
    variables: list[str]
    p: int
    coefs: np.ndarray
    intercept: np.ndarray
    sigma: np.ndarray
    se: np.ndarray
    residuals: np.ndarray
    rows: np.ndarray
    n_obs: int
    df_resid: int
    bic: float
    spectral_radius: float
    penalty: str | None
    alpha: float
    values: np.ndarray
    xtx_inv: np.ndarray

    @property
    def stable(self) -> bool:
        """Spectral radius of the companion matrix below one."""
        return self.spectral_radius < 1.0

    @property
    def contemporaneous(self) -> np.ndarray:
        """Partial correlations of the innovations (unit diagonal)."""
        return partial_correlation(self.sigma)

    def temporal_network(self) -> pd.DataFrame:
        """Tidy lagged edges: lag, source, target, coef, se, t, p."""
        p, K, _ = self.coefs.shape
        lag, tgt, src = np.meshgrid(np.arange(1, p + 1), np.arange(K), np.arange(K), indexing="ij")
        t = self.coefs / self.se
        v = np.asarray(self.variables)
        return pd.DataFrame({"subject": self.subject, "lag": lag.ravel(), "source": v[src.ravel()],
                             "target": v[tgt.ravel()], "coef": self.coefs.ravel(), "se": self.se.ravel(),
                             "t": t.ravel(), "p": 2 * stats.t.sf(np.abs(t.ravel()), max(self.df_resid, 1))})

    def contemporaneous_network(self) -> pd.DataFrame:
        """Tidy undirected edges: a, b, pcor."""
        i, j = np.triu_indices(len(self.variables), 1)
        v = np.asarray(self.variables)
        return pd.DataFrame({"subject": self.subject, "a": v[i], "b": v[j], "pcor": self.contemporaneous[i, j]})


def _as_values(series, variables) -> tuple[np.ndarray, list[str], str]:
    if isinstance(series, PersonSeries):
        return series.values, list(series.variables), series.subject
    V = np.asarray(series, float)
    if V.ndim != 2:
        raise ValueError("series must be a PersonSeries or a (T, K) array")
    return V, list(variables) if variables is not None else [f"y{k}" for k in range(V.shape[1])], ""


def _estimate(Y: np.ndarray, X: np.ndarray, penalty: Penalty, alpha: float | str) -> np.ndarray:
    """Coefficients (1 + K p, K), intercept in row 0. Intercepts are never penalised."""
    n, q = X.shape
    Xc = np.hstack([np.ones((n, 1)), X])
    if penalty is None or (penalty == "ridge" and alpha == 0):
        return np.linalg.lstsq(Xc, Y, rcond=None)[0]
    if penalty == "ridge":
        D = np.eye(q + 1) * float(alpha)
        D[0, 0] = 0.0
        return np.linalg.solve(Xc.T @ Xc + D, Xc.T @ Y)
    if penalty == "lasso":
        from ..errors import require_extra
        require_extra("sklearn", "ml", "penalty='lasso'")
        from sklearn.linear_model import Lasso, LassoLarsIC
        B = np.empty((q + 1, Y.shape[1]))
        for k in range(Y.shape[1]):
            m = (LassoLarsIC(criterion="bic", noise_variance=None if n > q + 1 else 1.0) if alpha == "bic"
                 else Lasso(alpha=float(alpha), max_iter=10000)).fit(X, Y[:, k])
            B[0, k], B[1:, k] = m.intercept_, m.coef_
        return B
    raise ValueError(f"penalty must be None, 'ridge' or 'lasso', not {penalty!r}")


def _check_size(n: int, K: int, p: int, who: str) -> int:
    df = n - (K * p + 1)
    if df < K + 1:
        raise InsufficientDataError(
            f"{who}VAR({p}) on {K} variables has {K * p + 1} coefficients per equation but only {n} complete "
            f"lagged pairs; at least {K * p + K + 2} are needed for an invertible residual covariance")
    return df


def select_order(series: PersonSeries | np.ndarray, max_p: int = 3) -> pd.DataFrame:
    """BIC of VAR(1..max_p) on a common sample.

    All orders are compared on the rows valid for the largest order, so the
    criterion compares models rather than sample sizes. Orders the data
    cannot identify are left out.

    Returns
    -------
    DataFrame with columns p, n_obs, bic (lower is better).
    """
    V, _, _ = _as_values(series, None)
    K = V.shape[1]
    Y, X, _ = lagged_design(V, max_p)
    n = Y.shape[0]
    out = []
    for p in range(1, max_p + 1):
        if n - (K * p + 1) < K + 1:
            break
        Xp = X[:, :K * p]
        B = _estimate(Y, Xp, None, 0.0)
        R = Y - np.hstack([np.ones((n, 1)), Xp]) @ B
        logdet = np.linalg.slogdet(R.T @ R / n)[1]
        out.append((p, n, logdet + np.log(n) / n * K * (K * p + 1)))
    if not out:
        _check_size(n, K, 1, "")
    return pd.DataFrame(out, columns=["p", "n_obs", "bic"])


def fit_var(series: PersonSeries | np.ndarray, p: int | Literal["bic"] = 1, *, max_p: int = 3,
            penalty: Penalty = None, alpha: float | Literal["bic"] = 0.0,
            variables: list[str] | None = None) -> VARFit:
    """Fit a person-specific VAR(p) by (penalised) least squares.

    Parameters
    ----------
    series : PersonSeries or ndarray (T, K)
        One person's series on a regular grid with NaN for missing steps.
        Only complete lagged pairs are used (see ``lagged_design``).
    p : int or "bic"
        Lag order, or choose 1..``max_p`` by BIC (:func:`select_order`).
        With fewer than ~50 pairs BIC almost always picks 1; that is the data
        speaking, not a property of the process.
    penalty : None, "ridge" or "lasso"
        Shrinkage of the lagged coefficients. Ridge (``alpha`` = penalty
        weight) stabilises noisy fits; lasso (``alpha`` a weight, or ``"bic"``
        to choose it per equation) sets weak edges exactly to zero. Penalties
        act on the predictors' own scale, so standardise the panel first.
        Penalised fits have no analytic standard errors.
    variables : list of str, optional
        Names when ``series`` is a bare array.

    Raises
    ------
    InsufficientDataError
        Fewer complete lagged pairs than the model has parameters plus K+1.

    Warns
    -----
    SmallSampleWarning
        Fewer than five pairs per coefficient per equation.
    UnstableVARWarning
        Estimated spectral radius >= 1.
    """
    V, names, subject = _as_values(series, variables)
    K = V.shape[1]
    who = f"subject {subject}: " if subject else ""
    if p == "bic":
        p = int(select_order(V, max_p).sort_values("bic").iloc[0]["p"])
    Y, X, rows = lagged_design(V, p)
    n = Y.shape[0]
    df = _check_size(n, K, p, who)
    if n < 5 * (K * p + 1):
        warnings.warn(f"{who}{n} lagged pairs for {K * p + 1} coefficients per equation; estimates are noisy "
                      "and analytic standard errors optimistic", SmallSampleWarning, stacklevel=2)
    B = _estimate(Y, X, penalty, alpha)
    Xc = np.hstack([np.ones((n, 1)), X])
    R = Y - Xc @ B
    sigma = R.T @ R / df
    coefs = B[1:].T.reshape(K, p, K).transpose(1, 0, 2)
    xtx_inv = np.linalg.pinv(Xc.T @ Xc)
    if penalty is None:
        se = np.sqrt(np.outer(np.diag(sigma), np.diag(xtx_inv)[1:])).reshape(K, p, K).transpose(1, 0, 2)
    else:
        se = np.full_like(coefs, np.nan)
    rho = spectral_radius(coefs)
    if rho >= 1:
        warnings.warn(f"{who}spectral radius {rho:.2f} >= 1: the fitted VAR is not stationary; detrend or "
                      "reconsider the model before interpreting its networks", UnstableVARWarning, stacklevel=2)
    logdet = np.linalg.slogdet(R.T @ R / n)[1]
    return VARFit(subject=subject, variables=names, p=p, coefs=coefs, intercept=B[0], sigma=sigma, se=se,
                  residuals=R, rows=rows, n_obs=n, df_resid=df, bic=float(logdet + np.log(n) / n * K * (K * p + 1)),
                  spectral_radius=rho, penalty=penalty, alpha=alpha, values=V, xtx_inv=xtx_inv)


# ---- impulse responses ------------------------------------------------------------------------
def impulse_response(fit: VARFit | np.ndarray, horizon: int = 10, *, orthogonal: bool = False,
                     sigma: np.ndarray | None = None) -> np.ndarray:
    """Impulse-response functions of a VAR.

    Parameters
    ----------
    fit : VARFit or ndarray (p, K, K)
    horizon : int
    orthogonal : bool
        Shocks of one innovation standard deviation, orthogonalised by the
        Cholesky factor of ``sigma``. The result then depends on the variable
        order (earlier variables are allowed to move later ones within the
        step, not vice versa); unit, non-orthogonal shocks do not.

    Returns
    -------
    ndarray, shape (horizon + 1, K, K)
        ``irf[h, i, j]``: response of variable i, h steps after a shock to j.
    """
    coefs = fit.coefs if isinstance(fit, VARFit) else np.asarray(fit, float)
    if coefs.ndim == 2:
        coefs = coefs[None]
    p, K, _ = coefs.shape
    phi = np.zeros((horizon + 1, K, K))
    phi[0] = np.eye(K)
    for h in range(1, horizon + 1):
        phi[h] = sum(coefs[l - 1] @ phi[h - l] for l in range(1, min(h, p) + 1))
    if orthogonal:
        S = fit.sigma if sigma is None and isinstance(fit, VARFit) else sigma
        if S is None:
            raise ValueError("orthogonal responses need the innovation covariance")
        phi = phi @ np.linalg.cholesky(S)
    return phi


# ---- bootstrap ---------------------------------------------------------------------------------
@dataclass
class VARBootstrap:
    """Bootstrap distribution of a VAR fit.

    ``lower``/``upper`` are percentile intervals. With short series the
    bootstrap distribution inherits the small-sample bias of least squares
    (autoregressive effects shrunk towards zero), so intervals are honest
    about width but can be shifted; widths, not just centres, are the point.
    """
    fit: VARFit
    draws: np.ndarray            # (B, p, K, K)
    intercepts: np.ndarray       # (B, K)
    sigmas: np.ndarray           # (B, K, K)
    level: float
    method: str

    def _q(self, a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lo = (1 - self.level) / 2
        return np.nanquantile(a, lo, axis=0), np.nanquantile(a, 1 - lo, axis=0)

    @property
    def lower(self) -> np.ndarray:
        return self._q(self.draws)[0]

    @property
    def upper(self) -> np.ndarray:
        return self._q(self.draws)[1]

    @property
    def sd(self) -> np.ndarray:
        return np.nanstd(self.draws, 0, ddof=1)

    @property
    def prop_stable(self) -> float:
        """Share of draws whose VAR is stationary."""
        return float(np.mean([spectral_radius(d) < 1 for d in self.draws]))

    def table(self) -> pd.DataFrame:
        """The fit's temporal network with bootstrap sd and interval columns."""
        t = self.fit.temporal_network()
        return t.assign(boot_sd=self.sd.ravel(), lower=self.lower.ravel(), upper=self.upper.ravel(),
                        excludes_zero=(self.lower.ravel() > 0) | (self.upper.ravel() < 0))

    def irf(self, horizon: int = 10, *, orthogonal: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Percentile bands for :func:`impulse_response`, each (horizon+1, K, K)."""
        r = np.stack([impulse_response(d, horizon, orthogonal=orthogonal, sigma=s)
                      for d, s in zip(self.draws, self.sigmas)])
        return self._q(r)


def _batch_ols(Y: np.ndarray, X: np.ndarray, ridge: float) -> np.ndarray:
    """Least squares for a stack of designs: Y (B, n, K), X (B, n, q) -> (B, 1+q, K)."""
    Xc = np.concatenate([np.ones(X.shape[:2] + (1,)), X], axis=2)
    D = np.eye(Xc.shape[2]) * ridge
    D[0, 0] = 0
    G = np.einsum("bni,bnj->bij", Xc, Xc) + D + 1e-10 * np.eye(Xc.shape[2])
    return np.linalg.solve(G, np.einsum("bni,bnk->bik", Xc, Y))


def bootstrap_var(fit: VARFit, n_boot: int = 500, *, method: Literal["residual", "block"] = "residual",
                  block_length: int | None = None, level: float = 0.95,
                  rng: np.random.Generator | int | None = None) -> VARBootstrap:
    """Bootstrap confidence intervals for a person-specific VAR.

    Parameters
    ----------
    method : "residual" or "block"
        ``"residual"`` regenerates the whole series recursively from the
        fitted model with resampled residual vectors (keeping their
        contemporaneous correlation), then re-imposes the original missing
        pattern and refits: it assumes the VAR is correct. ``"block"`` resamples
        moving blocks of consecutive lagged pairs: weaker assumptions, but
        with 20 pairs only a few distinct blocks exist and intervals get
        unreliable. Residual is the better default for short series.
    block_length : int, optional
        Defaults to ``ceil(n_obs ** (1/3))``.
    """
    rng = np.random.default_rng(rng)
    V, p, K = fit.values, fit.p, len(fit.variables)
    Y0, X0, rows = lagged_design(V, p)
    n = Y0.shape[0]
    if method == "residual":
        if not fit.stable:
            warnings.warn("residual bootstrap of an unstable VAR generates explosive series",
                          UnstableVARWarning, stacklevel=2)
        R = fit.residuals - fit.residuals.mean(0)
        T = V.shape[0]
        start = np.where(np.isfinite(V[:p]), V[:p], np.nanmean(V, 0))
        sim = np.empty((n_boot, T, K))
        sim[:, :p] = start
        E = R[rng.integers(0, n, (n_boot, T))]
        for t in range(p, T):
            sim[:, t] = fit.intercept + E[:, t] + sum(sim[:, t - l] @ fit.coefs[l - 1].T for l in range(1, p + 1))
        Yb = sim[:, rows]
        Xb = np.concatenate([sim[:, rows - l] for l in range(1, p + 1)], axis=2)
    elif method == "block":
        L = block_length or int(np.ceil(n ** (1 / 3)))
        starts = rng.integers(0, n - L + 1, (n_boot, int(np.ceil(n / L))))
        idx = (starts[:, :, None] + np.arange(L)).reshape(n_boot, -1)[:, :n]
        Yb, Xb = Y0[idx], X0[idx]
    else:
        raise ValueError("method must be 'residual' or 'block'")
    if fit.penalty == "lasso":
        B = np.stack([_estimate(y, x, "lasso", fit.alpha) for y, x in zip(Yb, Xb)])
    else:
        B = _batch_ols(Yb, Xb, float(fit.alpha) if fit.penalty == "ridge" else 0.0)
    Xc = np.concatenate([np.ones(Xb.shape[:2] + (1,)), Xb], axis=2)
    Rb = Yb - np.einsum("bnq,bqk->bnk", Xc, B)
    sigmas = np.einsum("bni,bnj->bij", Rb, Rb) / fit.df_resid
    draws = B[:, 1:].transpose(0, 2, 1).reshape(n_boot, K, p, K).transpose(0, 2, 1, 3)
    return VARBootstrap(fit=fit, draws=draws, intercepts=B[:, 0], sigmas=sigmas, level=level, method=method)


# ---- Granger-type tests ------------------------------------------------------------------------
def _wald(V: np.ndarray, p: int) -> np.ndarray:
    """F statistic (K, K) that all lags of source j are zero in the equation of target i."""
    Y, X, _ = lagged_design(V, p)
    n, K = Y.shape
    if n - (K * p + 1) < 2:
        return np.full((K, K), np.nan)
    Xc = np.hstack([np.ones((n, 1)), X])
    G = np.linalg.pinv(Xc.T @ Xc)
    B = G @ Xc.T @ Y
    R = Y - Xc @ B
    s2 = (R ** 2).sum(0) / (n - K * p - 1)
    F = np.empty((K, K))
    for j in range(K):
        idx = 1 + j + K * np.arange(p)
        Ginv = np.linalg.inv(G[np.ix_(idx, idx)])
        b = B[idx]                                    # (p, K targets)
        F[:, j] = np.einsum("li,lm,mi->i", b, Ginv, b) / (p * s2)
    return F


def granger_tests(fit: VARFit, *, method: Literal["analytic", "surrogate"] = "analytic",
                  n_surrogates: int = 999, min_shift: int = 3,
                  rng: np.random.Generator | int | None = None) -> pd.DataFrame:
    """Per-edge tests that source j's lags add nothing to predicting target i.

    Parameters
    ----------
    method : "analytic" or "surrogate"
        ``"analytic"``: F test (t test when p = 1) on ``df_resid`` degrees of
        freedom. It assumes Gaussian innovations and many pairs per parameter
        and is liberal for short, strongly autocorrelated series.
        ``"surrogate"``: circular-shift null. The source series is rotated
        against all others by ``min_shift .. T-min_shift`` steps, which keeps
        its autocorrelation and missingness but destroys its timing relation to
        the target; the observed F is ranked among the surrogate F values.
        Self-loops cannot be tested that way and keep the analytic p value
        (``null`` column says which).
    n_surrogates : int
        Upper limit on shifts; when the series allows fewer distinct shifts all
        are used. With T steps there are only ~T - 2*min_shift of them, so the
        smallest attainable p is about 1/(T - 2*min_shift + 1): with T = 20 a
        single person's edge can never reach p < .05. That is a property of
        the data; pool over people (:func:`~karun.dynamics.lagged_chain`)
        to gain resolution.

    Returns
    -------
    DataFrame
        subject, source, target, F, df1, df2, p, q (BH-FDR over all edges), null.
    """
    if fit.penalty is not None:
        raise DynamicsError("Granger tests need the unpenalised least-squares fit; refit with penalty=None")
    V, p = fit.values, fit.p
    K, T = V.shape[1], V.shape[0]
    F = _wald(V, p)
    pval = stats.f.sf(F, p, fit.df_resid)
    null = np.full((K, K), "analytic", dtype=object)
    if method == "surrogate":
        rng = np.random.default_rng(rng)
        shifts = np.arange(min_shift, T - min_shift + 1)
        if shifts.size > n_surrogates:
            shifts = rng.choice(shifts, n_surrogates, replace=False)
        if shifts.size < 19:
            warnings.warn(f"only {shifts.size} circular shifts are possible with T = {T}; the smallest attainable "
                          f"p value is {1 / (shifts.size + 1):.3f}", SmallSampleWarning, stacklevel=2)
        for j in range(K):
            S = np.empty((shifts.size, K))
            for k, s in enumerate(shifts):
                W = V.copy()
                W[:, j] = np.roll(V[:, j], s)
                S[k] = _wald(W, p)[:, j]
            cross = np.arange(K) != j
            ge = (S[:, cross] >= F[cross, j]) | ~np.isfinite(S[:, cross])
            pval[cross, j] = (1 + ge.sum(0)) / (1 + shifts.size)
            null[cross, j] = "circular-shift"
    elif method != "analytic":
        raise ValueError("method must be 'analytic' or 'surrogate'")
    tgt, src = np.meshgrid(np.arange(K), np.arange(K), indexing="ij")
    v = np.asarray(fit.variables)
    return pd.DataFrame({"subject": fit.subject, "source": v[src.ravel()], "target": v[tgt.ravel()],
                         "F": F.ravel(), "df1": p, "df2": fit.df_resid, "p": pval.ravel(),
                         "q": fdr_bh(pval.ravel()), "null": null.ravel()})
