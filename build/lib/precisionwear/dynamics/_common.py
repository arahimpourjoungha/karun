"""Exceptions, warnings and the lag-respecting design shared by the dynamics models."""
from __future__ import annotations

import numpy as np

from ..errors import InsufficientDataError as _InsufficientData, PrecisionwearError, PrecisionwearWarning


class DynamicsError(PrecisionwearError, ValueError):
    """A dynamic model cannot be estimated from the data it was given."""


class InsufficientDataError(DynamicsError, _InsufficientData):
    """Too few complete lagged pairs to identify the requested model."""


class SmallSampleWarning(PrecisionwearWarning):
    """The model is identified, but with so few lagged pairs per parameter that
    point estimates are noisy and analytic standard errors optimistic."""


class UnstableVARWarning(PrecisionwearWarning, RuntimeWarning):
    """The estimated VAR has spectral radius >= 1: impulse responses do not decay
    and the process has no stationary mean, so the fit describes a trend or a
    misspecified model rather than within-person dynamics."""


class DataWarning(PrecisionwearWarning):
    """Input data were altered or dropped while building time series."""


def lagged_design(values: np.ndarray, p: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lag-respecting design matrix of a VAR(p) on a regular grid.

    A row is kept only when the outcome at ``t`` and every predictor at
    ``t-1 .. t-p`` were all observed, so a gap in the series removes the pairs
    that straddle it instead of pairing observations that are not ``p`` steps
    apart.

    Parameters
    ----------
    values : ndarray, shape (T, K)
        One person's series on a regular grid, NaN where missing.
    p : int
        Lag order.

    Returns
    -------
    Y : ndarray, shape (n, K)
        Outcomes at the kept time points.
    X : ndarray, shape (n, K * p)
        Lagged predictors, lag-major: columns ``(l-1)*K .. l*K-1`` hold lag ``l``.
    rows : ndarray of int, shape (n,)
        Grid indices ``t`` of the kept outcomes.
    """
    values = np.asarray(values, float)
    T, K = values.shape
    if T <= p:
        return np.empty((0, K)), np.empty((0, K * p)), np.empty(0, int)
    Y = values[p:]
    X = np.hstack([values[p - l:T - l] for l in range(1, p + 1)])
    ok = np.isfinite(Y).all(1) & np.isfinite(X).all(1)
    return Y[ok], X[ok], np.arange(p, T)[ok]


def partial_correlation(cov: np.ndarray) -> np.ndarray:
    """Partial correlations from a covariance matrix (unit diagonal)."""
    P = np.linalg.pinv(cov)
    d = np.sqrt(np.clip(np.diag(P), 1e-300, None))
    R = -P / np.outer(d, d)
    np.fill_diagonal(R, 1.0)
    return R


def spectral_radius(coefs: np.ndarray) -> float:
    """Largest eigenvalue modulus of the VAR companion matrix.

    ``coefs`` has shape (p, K, K) with ``coefs[l-1][i, j]`` the effect of
    variable ``j`` at lag ``l`` on variable ``i``.
    """
    p, K, _ = coefs.shape
    C = np.zeros((K * p, K * p))
    C[:K] = np.hstack(list(coefs))
    C[K:, :-K] = np.eye(K * (p - 1))
    return float(np.max(np.abs(np.linalg.eigvals(C))))
