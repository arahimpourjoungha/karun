"""How many sessions do I need?

If one session's map has reliability rho, the average of k parallel sessions
has the Spearman-Brown reliability

    R(k) = k rho / (1 + (k - 1) rho),

and reaching a target R* takes k* = R* (1 - rho) / (rho (1 - R*)) sessions.
rho is estimated from the observed reliability curve rather than assumed.
The curve correlates a k-session average with a fixed reference average of
n_ref sessions, and the correlation of two independent averages is the
geometric mean of their reliabilities, so

    r(k) = sqrt(R(n_ref) R(k)),

which is fitted to the curve by least squares (points where k overlaps the
reference are left out: shared sessions inflate r). The same fit to the
2.5th and 97.5th percentiles of r across random splits gives the band
(rho_lo, rho_hi) and hence (k_lo, k_hi). That band is the split-to-split
spread for this person's data, not a confidence interval for a population;
with few sessions it is wide, which is the honest answer.

Spearman-Brown assumes sessions are exchangeable. If the person is drifting,
more sessions average over different states, and the curve flattens below
the projection: compare the observed curve with ``projection`` before
trusting a k far beyond the data.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from ..core import Study
from ._gated import gated_maps
from .data import Source
from .reliability import reliability_curve


def spearman_brown(rho: float | np.ndarray, k: float | np.ndarray) -> np.ndarray:
    """Reliability of a k-session average given single-session reliability ``rho``."""
    rho, k = np.asarray(rho, float), np.asarray(k, float)
    return k * rho / (1 + (k - 1) * rho)


def sessions_for(rho: float | np.ndarray, target: float) -> np.ndarray:
    """Sessions needed to reach ``target`` reliability (inf when rho <= 0, 1 when rho >= target)."""
    if not 0 < target < 1:
        raise ValueError(f"target must be between 0 and 1, not {target}.")
    rho = np.asarray(rho, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.where(rho > 0, target * (1 - rho) / (rho * (1 - target)), np.inf)
    return np.where(np.isfinite(k), np.ceil(np.maximum(k, 1) - 1e-9), np.inf)


@dataclass
class SessionPlan:
    """``per_subject``: subject, rho, rho_lo, rho_hi, k_needed, k_lo, k_hi, n_sessions, extrapolated.

    ``k_lo`` comes from ``rho_hi`` (the optimistic end) and ``k_hi`` from
    ``rho_lo``. ``extrapolated`` is True when k_needed exceeds the sessions
    the person actually has. ``projection`` holds R(k) and its band for each
    subject; ``curve`` the observed reliability curve it was fitted to.
    """
    per_subject: pd.DataFrame
    projection: pd.DataFrame
    curve: pd.DataFrame
    target: float
    rho_median: float
    k_median: float


def fit_rho(k: np.ndarray, r: np.ndarray, n_ref: float) -> float:
    """Single-session reliability from curve points r(k) against an n_ref-session reference."""
    k, r = np.asarray(k, float), np.asarray(r, float)
    ok = np.isfinite(r)
    if ok.sum() == 0:
        return np.nan
    k, r = k[ok], r[ok]

    def loss(rho):
        return np.sum((np.sqrt(spearman_brown(rho, n_ref) * spearman_brown(rho, k)) - r) ** 2)
    if np.all(r <= 0):
        return 0.0
    return float(minimize_scalar(loss, bounds=(1e-6, 1 - 1e-6), method="bounded",
                                 options=dict(xatol=1e-6)).x)


def plan_sessions(study: Study, source: Source, *, target: float = 0.8, task: str | None = None,
                  n_iter: int = 300, k_max: int = 60, rng: np.random.Generator | int | None = None,
                  override: bool = False) -> SessionPlan:
    """Sessions per person needed for a ``target`` map reliability, with an uncertainty band.

    Gated as ``session_planner`` (a person needs 4 sessions for a curve at
    all; the more they have, the less the answer is an extrapolation).
    """
    maps, _, _ = gated_maps(study, source, "session_planner", task=task, override=override)
    curve = reliability_curve(study, source, task=task, null="none", n_iter=n_iter, rng=rng, override=override)
    n_by_subject = pd.Series([m.subject for m in maps]).value_counts()
    rows, proj = [], []
    ks = np.arange(1, k_max + 1)
    for sb, g in curve.groupby("subject", sort=False):
        g = g[g["overlap"] == 0]
        n_ref = float(g["n_reference"].iloc[0]) if len(g) else np.nan
        rho, lo, hi = (fit_rho(g["k"], g[c], n_ref) for c in ("r", "r_lo", "r_hi"))
        k_need, k_lo, k_hi = (float(sessions_for(v, target)) for v in (rho, hi, lo))
        rows.append([sb, rho, lo, hi, k_need, k_lo, k_hi, int(n_by_subject.get(sb, 0)),
                     k_need > n_by_subject.get(sb, 0)])
        proj.append(pd.DataFrame({"subject": sb, "k": ks, "reliability": spearman_brown(rho, ks),
                                  "lo": spearman_brown(lo, ks), "hi": spearman_brown(hi, ks)}))
    if not rows:
        raise ValueError("No subject produced a reliability curve to plan from.")
    per = pd.DataFrame(rows, columns=["subject", "rho", "rho_lo", "rho_hi", "k_needed", "k_lo", "k_hi",
                                      "n_sessions", "extrapolated"])
    rho_med = float(per["rho"].median())
    return SessionPlan(per, pd.concat(proj, ignore_index=True), curve, target, rho_med,
                       float(sessions_for(rho_med, target)))
