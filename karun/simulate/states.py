"""Latent daily states: trait means plus a person-specific VAR(1)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_discrete_lyapunov
from scipy.signal import lfilter

from .config import StateConfig
from .design import child_rng

MAX_SPECTRAL_RADIUS = 0.95


@dataclass
class Dynamics:
    """One subject's state process.

    ``A`` is the VAR(1) matrix (row = today's state, column = yesterday's),
    ``Q`` the innovation covariance, ``mu`` the trait means (raw units),
    ``u = mu / trait_sd`` the trait levels in between-person SD units and
    ``Sigma`` the stationary within-person covariance solving
    ``Sigma = A Sigma A' + Q``; ``sd = sqrt(diag(Sigma))``.
    """
    A: np.ndarray
    Q: np.ndarray
    mu: np.ndarray
    u: np.ndarray
    Sigma: np.ndarray

    @property
    def sd(self) -> np.ndarray:
        return np.sqrt(np.diag(self.Sigma))

    @property
    def R(self) -> np.ndarray:
        """Stationary within-person correlation matrix."""
        return self.Sigma / np.outer(self.sd, self.sd)


def _check_shape(cfg: StateConfig) -> int:
    K = len(cfg.names)
    for name in ("cross_lag", "innovation_corr"):
        if np.shape(getattr(cfg, name)) != (K, K):
            raise ValueError(f"StateConfig.{name} must be {K} x {K} for states {cfg.names}")
    for name in ("innovation_sd", "intervention_shift"):
        if len(getattr(cfg, name)) != K:
            raise ValueError(f"StateConfig.{name} must have {K} entries")
    for g, m in cfg.group_means.items():
        if len(m) != K:
            raise ValueError(f"StateConfig.group_means[{g!r}] must have {K} entries")
    return K


def draw_dynamics(cfg: StateConfig, groups: list[str], seed: int) -> list[Dynamics]:
    """Draw each subject's trait means and VAR(1) parameters.

    A subject whose drawn ``A`` is not comfortably stationary is shrunk to
    spectral radius 0.95; the matrix stored is the one used.
    """
    K = _check_shape(cfg)
    rng = child_rng(seed, "states", "dynamics")
    D = np.diag(cfg.innovation_sd)
    Q = D @ np.asarray(cfg.innovation_corr, float) @ D
    if np.linalg.eigvalsh(Q).min() <= 0:
        raise ValueError("StateConfig.innovation_corr is not positive definite")
    cross = np.asarray(cfg.cross_lag, float).copy()
    np.fill_diagonal(cross, 0.0)
    out = []
    for g in groups:
        A = cross + cfg.cross_lag_sd * rng.standard_normal((K, K)) * (cross != 0)
        A[np.diag_indices(K)] = cfg.autoregression + cfg.autoregression_sd * rng.standard_normal(K)
        rho = np.abs(np.linalg.eigvals(A)).max()
        if rho > MAX_SPECTRAL_RADIUS:
            A *= MAX_SPECTRAL_RADIUS / rho
        mu = np.asarray(cfg.group_means.get(g, np.zeros(K)), float) * cfg.trait_sd \
            + cfg.trait_sd * rng.standard_normal(K)
        Sigma = solve_discrete_lyapunov(A, Q)
        out.append(Dynamics(A=A, Q=Q.copy(), mu=mu, u=mu / cfg.trait_sd, Sigma=(Sigma + Sigma.T) / 2))
    return out


def simulate_states(dyn: Dynamics, n_days: int, treatment_start_day: int | None,
                    shift: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Daily states ``x`` (raw), their within-person standardised deviation ``z`` and the treated flag.

    ``x_t = mu + shift * sd * treated_t + e_t`` with ``e_t = A e_{t-1} + eta_t``,
    ``eta_t ~ N(0, Q)`` and ``e_0`` drawn from the stationary distribution, so
    there is no burn-in transient. ``z = (x - mu) / sd`` therefore has unit
    within-person variance in the baseline phase and carries the treatment
    shift afterwards.
    """
    K = dyn.A.shape[0]
    L = np.linalg.cholesky(dyn.Q)
    eta = rng.standard_normal((n_days, K)) @ L.T
    e = np.empty((n_days, K))
    e[0] = np.linalg.cholesky(dyn.Sigma) @ rng.standard_normal(K)
    for t in range(1, n_days):
        e[t] = dyn.A @ e[t - 1] + eta[t]
    treated = np.zeros(n_days, bool)
    if treatment_start_day is not None:
        treated[int(treatment_start_day):] = True
    x = dyn.mu + e + np.outer(treated, np.asarray(shift) * dyn.sd)
    return x, (x - dyn.mu) / dyn.sd, treated


INTRADAY_STEP = 5          # minutes per step of the within-day process


@dataclass
class Intraday:
    """A subject's within-day state deviations on a 5-minute grid from the first study midnight.

    ``z[i, k]`` is state ``k`` in daily within-person SD units at minutes
    ``[5 i, 5 i + 5)``; :meth:`at` looks it up for (day, minute-of-day).
    """
    z: np.ndarray

    def at(self, day, minute) -> np.ndarray:
        i = (np.asarray(day, int) * 1440 + np.asarray(minute, int)) // INTRADAY_STEP
        return self.z[np.clip(i, 0, len(self.z) - 1)]


def simulate_intraday(n_days: int, sd: float, tau_minutes: float, corr: np.ndarray,
                      rng: np.random.Generator) -> Intraday:
    """Stationary Ornstein-Uhlenbeck deviations, SD ``sd`` and time constant ``tau_minutes``."""
    K = corr.shape[0]
    n = (n_days + 1) * 1440 // INTRADAY_STEP
    phi = float(np.exp(-INTRADAY_STEP / tau_minutes))
    L = np.linalg.cholesky(np.asarray(corr, float))
    eta = rng.standard_normal((n, K)) @ L.T
    z = np.empty((n, K))
    z[0] = sd * eta[0]
    scale = sd * np.sqrt(1 - phi * phi)
    z[1:] = lfilter([scale], [1, -phi], eta[1:], axis=0, zi=(phi * z[0])[None, :])[0]
    return Intraday(z)
