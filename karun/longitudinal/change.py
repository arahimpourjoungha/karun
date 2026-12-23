"""Is a person's series flat, drifting, or shifting?

Three explanations of one person's session series are fitted and compared by
BIC: a constant level, a linear drift over time, and a step at an
exhaustively searched session. BIC alone is not a test. On pure noise the
searched step finds the best of n - 2*min_shift + 1 splits and beats the
constant model far more often than 5% of the time, so a "step" picked by
BIC on noise is routine. Detection is therefore decided by a permutation
test of the omnibus statistic

    G = BIC(constant) - min(BIC(trend), BIC(step)),

the evidence for *any* change, recomputed with the session order shuffled
(which keeps the values and destroys temporal structure), or against
stationary AR(1) series (below). Either way its false-positive rate does
not depend on how much the search found. The BIC choice then says
which kind of change it was.

The shuffle null assumes sessions are exchangeable given no change.
Autocorrelated noise (slow wandering without a trend) violates it: runs of
high or low sessions look like change against shuffled series, so the
shuffle test is liberal. The default, ``null='ar1'``, replaces the shuffle
by a parametric bootstrap from a stationary AR(1) process. Its coefficient
is estimated from the residuals of the best change model (so that a real
step or trend is not mistaken for autocorrelation), pooled over the
study's series by default, and corrected for short-series bias by indirect
inference. A study-wide coefficient assumes the series share one carry-over;
when it differs between people or elements, pool within the group that
shares it (``rho_pool='subject'`` or ``'element'``). ``G`` is invariant to the level and scale of the series, so the
bootstrap series need only the coefficient. Use the AR(1) null when the
question is whether the level shifted beyond what stationary carry-over from
session to session produces; use the shuffle when any departure from
exchangeable sessions counts as change.
"""
from __future__ import annotations

import warnings
from functools import lru_cache

import numpy as np
import pandas as pd
from wnirs.analysis import fdr_bh
from wnirs.analysis.change_point import fit_series

from ..core import Study
from ..errors import KarunWarning
from ._gated import gated_table
from .data import Source, TimeAxis, time_axis

MIN_POOL = 10

COLUMNS = ["subject", "element", "n_sessions", "model", "detected", "model_bic", "slope", "step_after",
           "step_size", "bic_constant", "bic_trend", "bic_step", "p_change", "q_change", "p_trend", "p_step", "rho"]


def change_detection(study: Study, source: Source, *, task: str | None = None, n_perm: int = 2000,
                     min_shift: int = 3, alpha: float = 0.05, time: TimeAxis = "order",
                     null: str = "ar1", rho_pool: str = "study", rng: np.random.Generator | int | None = None,
                     override: bool = False) -> pd.DataFrame:
    """Constant vs drift vs step for every subject and element.

    Parameters
    ----------
    min_shift : int
        Fewest sessions on either side of a step; a "step" one session from
        the end is an outlier, not a shift.
    alpha : float
        Level for ``detected`` (on ``q_change``, BH across the elements of one
        subject: one person's flat data must not buy another's significance).
    time : {'order', 'start'}
        Axis of the drift: session order (gaps respected) or days.
    null : {'ar1', 'shuffle'}
        Reference distribution of ``p_change``: shuffled session order
        (exchangeable sessions) or a stationary AR(1) bootstrap (sessions that
        carry over; see the module docstring). The AR(1) process runs on
        session order whatever ``time`` is. ``p_trend`` and ``p_step`` always
        come from the shuffle.
    rho_pool : {'study', 'subject', 'element', 'series'}
        For ``null='ar1'``: estimate one coefficient for all series (the
        default; one short series hardly identifies it, and a single
        series' estimate leaves the test liberal), one per person (pooled
        over that person's elements), one per element (pooled over people),
        or one per series. A study-wide coefficient assumes the series share
        one carry-over: where it differs between people or elements, the test
        is liberal for the more autocorrelated series and conservative for the
        others, and pooling within the group that shares it ('subject' or
        'element', with at least ten series per group) restores calibration.

    Returns
    -------
    DataFrame
        One row per subject x element: ``model`` is the BIC choice when change
        is detected and 'constant' otherwise; ``model_bic`` the unconditional
        BIC choice; ``slope`` per unit of ``time``; ``step_after`` the last
        session before the best step and ``step_size`` the jump; per-model
        BIC; ``p_change`` (omnibus permutation p) and ``q_change``;
        ``p_trend``/``p_step`` the model-specific permutation p values;
        ``rho`` the bias-corrected AR(1) coefficient of the null (NaN for
        the shuffle).
    """
    if null not in ("shuffle", "ar1"):
        raise ValueError(f"null must be 'shuffle' or 'ar1', not {null!r}.")
    if rho_pool not in ("study", "subject", "element", "series"):
        raise ValueError(f"rho_pool must be 'study', 'subject', 'element' or 'series', not {rho_pool!r}.")
    T, _ = gated_table(study, source, "change_detection", task=task, override=override)
    T = T.assign(t=time_axis(T, time)).sort_values(["subject", "element", "order"], kind="stable")
    rng = np.random.default_rng(rng)
    groups = [(k, g) for k, g in T.groupby(["subject", "element"], sort=False)
              if len(g) >= max(8, 2 * min_shift + 2)]
    rho_of: dict = {}
    if null == "ar1" and rho_pool != "series" and groups:
        pool_key = {"study": lambda k: None, "subject": lambda k: k[0], "element": lambda k: k[1]}[rho_pool]
        by: dict = {}
        for k, g in groups:
            by.setdefault(pool_key(k), []).append((g["value"].to_numpy(float), g["t"].to_numpy(float)))
        rho_of = {pk: pooled_ar1_rho(v, min_shift) for pk, v in by.items()}
        fewest = min(len(v) for v in by.values())
        if fewest < MIN_POOL:
            warnings.warn(f"The AR(1) null was estimated from {fewest} series; with fewer than {MIN_POOL} the "
                          "coefficient is poorly determined and the test tends to be liberal. Pool over more "
                          "series or read p_change with caution.", KarunWarning, stacklevel=2)
    elif null == "ar1" and rho_pool == "series":
        warnings.warn("rho_pool='series' estimates the AR(1) null from each short series alone, which leaves "
                      "the test liberal; 'study' is calibrated when sessions share one carry-over.",
                      KarunWarning, stacklevel=2)
    rows = []
    for (sb, el), g in groups:
        y, t = g["value"].to_numpy(float), g["t"].to_numpy(float)
        model, slope, at, size, p_trend, p_step = fit_series(y, t, n_perm=n_perm, min_shift=min_shift, rng=rng)
        pooled = rho_of.get({"study": None, "subject": sb, "element": el}[rho_pool]) if rho_of else None
        p_change, bic, rho = change_test(y, t, null=null, n_perm=n_perm, min_shift=min_shift, rho=pooled, rng=rng)
        step_after = g["session"].iloc[int(at) - 1] if np.isfinite(at) else None
        rows.append([sb, el, len(g), "", False, model, slope, step_after, size, *bic, p_change, np.nan,
                     p_trend, p_step, rho])
    if not rows:
        raise ValueError("No subject had a long enough ordered series to test for change.")
    out = pd.DataFrame(rows, columns=COLUMNS)
    out["q_change"] = out.groupby("subject")["p_change"].transform(lambda p: fdr_bh(p.to_numpy()))
    out["detected"] = out["q_change"] < alpha
    out["model"] = np.where(out["detected"], out["model_bic"], "constant")
    return out


def change_test(y: np.ndarray, t: np.ndarray, *, null: str = "shuffle", n_perm: int = 2000, min_shift: int = 3,
                rho: float | None = None,
                rng: np.random.Generator | int | None = None) -> tuple[float, np.ndarray, float]:
    """Omnibus change test of one series: (p, BIC of the three models, AR(1) coefficient of the null).

    The statistic is ``G = BIC(constant) - min(BIC(trend), BIC(step))``; see
    :func:`change_detection` for the two nulls. For ``null='ar1'`` a
    ``rho`` estimated elsewhere (for example pooled over a study) is used if
    given, else the series' own :func:`ar1_null_rho`.
    """
    rng = np.random.default_rng(rng)
    y, t = np.asarray(y, float), np.asarray(t, float)
    bic = bic_models(y[None], t, min_shift)[0]
    gain = _gain(bic[None])[0]
    if null == "shuffle":
        ref, rho = rng.permuted(np.tile(y, (n_perm, 1)), axis=1), np.nan
    else:
        rho = ar1_null_rho(y, t, min_shift) if rho is None else float(rho)
        ref = ar1_series(rho, len(y), n_perm, rng)
    p = (1 + np.sum(_gain(bic_models(ref, t, min_shift)) >= gain - 1e-12)) / (n_perm + 1)
    return float(p), bic, rho


def ar1_null_rho(y: np.ndarray, t: np.ndarray, min_shift: int = 3) -> float:
    """AR(1) coefficient of the null for one series, corrected for the bias of short-series estimates.

    The raw estimate is the lag-one autocorrelation of the residuals of the
    best-fitting change model (trend or step, by BIC): residuals of the
    constant model would absorb a real step or trend as autocorrelation and
    cost power. In short series that estimate is strongly biased towards
    zero, more so because the change model soaks up slow wandering. The bias
    is removed by indirect inference: the coefficient returned is the one
    whose stationary AR(1) series, without change, give on average the raw
    estimate observed (a lookup on a simulated grid per series length).
    """
    raw = _raw_rho(np.asarray(y, float)[None], np.asarray(t, float), min_shift)[0]
    grid, mean_raw = _rho_map(len(y), min_shift)
    if raw <= mean_raw[0]:
        return float(grid[0])
    if raw >= mean_raw[-1]:
        return float(grid[-1])
    return float(np.interp(raw, mean_raw, grid))


def pooled_ar1_rho(series: list[tuple[np.ndarray, np.ndarray]], min_shift: int = 3) -> float:
    """One AR(1) coefficient for several series, by indirect inference on their mean raw estimate.

    Solves ``mean_i raw_i = mean_i m_{n_i}(rho)``, where ``m_n`` is the mean
    raw estimate of a length-``n`` stationary AR(1) series. With tens of
    series this pins down a coefficient that one short series cannot.
    """
    raws = [_raw_rho(np.asarray(y, float)[None], np.asarray(t, float), min_shift)[0] for y, t in series]
    target = float(np.mean(raws))
    grid = _rho_map(len(series[0][0]), min_shift)[0]
    curve = np.mean([_rho_map(len(y), min_shift)[1] for y, _ in series], axis=0)
    curve = np.maximum.accumulate(curve)
    if target <= curve[0]:
        return float(grid[0])
    if target >= curve[-1]:
        return float(grid[-1])
    return float(np.interp(target, curve, grid))


def _raw_rho(Y: np.ndarray, t: np.ndarray, min_shift: int) -> np.ndarray:
    """Lag-one autocorrelation of the best change model's residuals, for every row of ``Y``."""
    n = Y.shape[1]
    tc = t - t.mean()
    Yc = Y - Y.mean(axis=1, keepdims=True)
    r_trend = Yc - np.outer(Yc @ tc / (tc @ tc), tc)
    cuts = np.arange(min_shift, n - min_shift + 1)
    before = np.cumsum(Yc, axis=1)[:, cuts - 1]
    m = cuts[np.argmax(before**2 * (1 / cuts + 1 / (n - cuts)), axis=1)]
    idx = np.arange(n)[None, :]
    first = idx < m[:, None]
    cnt1 = m[:, None].astype(float)
    mean1 = np.sum(np.where(first, Y, 0), axis=1, keepdims=True) / cnt1
    mean2 = np.sum(np.where(first, 0, Y), axis=1, keepdims=True) / (n - cnt1)
    r_step = Y - np.where(first, mean1, mean2)
    bic = bic_models(Y, t, min_shift)
    R = np.where((bic[:, 1] <= bic[:, 2])[:, None], r_trend, r_step)
    den = np.sum(R**2, axis=1)
    return np.where(den > 0, np.sum(R[:, 1:] * R[:, :-1], axis=1) / np.where(den > 0, den, 1), 0.0)


@lru_cache(maxsize=64)
def _rho_map(n: int, min_shift: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean raw estimate (``_raw_rho``) of stationary AR(1) series of length ``n``, on a grid of rho."""
    grid = np.round(np.arange(-0.5, 0.951, 0.05), 2)
    rng = np.random.default_rng(20261222 + n)
    t = np.arange(n, dtype=float)
    mean_raw = np.array([_raw_rho(ar1_series(r, n, 2000, rng), t, min_shift).mean() for r in grid])
    # keep the map monotone so that it can be inverted
    return grid, np.maximum.accumulate(mean_raw)


def ar1_series(rho: float, n: int, reps: int, rng: np.random.Generator) -> np.ndarray:
    """``reps`` stationary AR(1) series of length ``n`` with unit innovation variance (reps x n)."""
    e = rng.standard_normal((reps, n))
    out = np.empty_like(e)
    out[:, 0] = e[:, 0] / np.sqrt(1 - rho**2)
    for i in range(1, n):
        out[:, i] = rho * out[:, i - 1] + e[:, i]
    return out


def bic_models(Y: np.ndarray, t: np.ndarray, min_shift: int) -> np.ndarray:
    """BIC of constant, linear-trend and best-step fits for every row of ``Y`` (rows x 3).

    Parameter counts are 1, 2 and 3 (the step location counts as a
    parameter); the shared variance parameter cancels from every comparison.
    The step search uses cumulative sums, so all splits of all rows are one
    vectorised pass.
    """
    n = Y.shape[1]
    Yc = Y - Y.mean(axis=1, keepdims=True)
    ss_c = np.sum(Yc**2, axis=1)
    tc = t - t.mean()
    ss_t = ss_c - (Yc @ tc) ** 2 / (tc @ tc)
    cuts = np.arange(min_shift, n - min_shift + 1)
    before = np.cumsum(Yc, axis=1)[:, cuts - 1]
    # between-split sum of squares of centred data: S^2/m + S^2/(n-m)
    explained = before**2 * (1 / cuts + 1 / (n - cuts))
    ss_s = ss_c - explained.max(axis=1)
    ss = np.maximum(np.column_stack((ss_c, ss_t, ss_s)), np.finfo(float).tiny)
    return n * np.log(ss / n) + np.array([1, 2, 3]) * np.log(n)


def _gain(bic: np.ndarray) -> np.ndarray:
    return bic[:, 0] - bic[:, 1:].min(axis=1)
