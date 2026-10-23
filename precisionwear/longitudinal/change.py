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
(which keeps the values and destroys temporal structure). Its false-positive
rate is the nominal one whatever the search did. The BIC choice then says
which kind of change it was.

The exchangeability null assumes sessions are independent given no change.
Strongly autocorrelated noise (slow wandering without a trend) violates it
and will be detected as change, which for a session series is arguably the
right answer: the level did move.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from wnirs.analysis import fdr_bh
from wnirs.analysis.change_point import fit_series

from ..core import Study
from ._gated import gated_table
from .data import Source, TimeAxis, time_axis

COLUMNS = ["subject", "element", "n_sessions", "model", "detected", "model_bic", "slope", "step_after",
           "step_size", "bic_constant", "bic_trend", "bic_step", "p_change", "q_change", "p_trend", "p_step"]


def change_detection(study: Study, source: Source, *, task: str | None = None, n_perm: int = 2000,
                     min_shift: int = 3, alpha: float = 0.05, time: TimeAxis = "order",
                     rng: np.random.Generator | int | None = None, override: bool = False) -> pd.DataFrame:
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

    Returns
    -------
    DataFrame
        One row per subject x element: ``model`` is the BIC choice when change
        is detected and 'constant' otherwise; ``model_bic`` the unconditional
        BIC choice; ``slope`` per unit of ``time``; ``step_after`` the last
        session before the best step and ``step_size`` the jump; per-model
        BIC; ``p_change`` (omnibus permutation p) and ``q_change``;
        ``p_trend``/``p_step`` the model-specific permutation p values.
    """
    T, _ = gated_table(study, source, "change_detection", task=task, override=override)
    T = T.assign(t=time_axis(T, time)).sort_values(["subject", "element", "order"], kind="stable")
    rng = np.random.default_rng(rng)
    rows = []
    for (sb, el), g in T.groupby(["subject", "element"], sort=False):
        if len(g) < max(8, 2 * min_shift + 2):
            continue
        y, t = g["value"].to_numpy(float), g["t"].to_numpy(float)
        model, slope, at, size, p_trend, p_step = fit_series(y, t, n_perm=n_perm, min_shift=min_shift, rng=rng)
        bic = bic_models(y[None], t, min_shift)[0]
        perm = rng.permuted(np.tile(y, (n_perm, 1)), axis=1)
        gain = _gain(bic[None])[0]
        p_change = (1 + np.sum(_gain(bic_models(perm, t, min_shift)) >= gain - 1e-12)) / (n_perm + 1)
        step_after = g["session"].iloc[int(at) - 1] if np.isfinite(at) else None
        rows.append([sb, el, len(g), "", False, model, slope, step_after, size, *bic, p_change, np.nan,
                     p_trend, p_step])
    if not rows:
        raise ValueError("No subject had a long enough ordered series to test for change.")
    out = pd.DataFrame(rows, columns=COLUMNS)
    out["q_change"] = out.groupby("subject")["p_change"].transform(lambda p: fdr_bh(p.to_numpy()))
    out["detected"] = out["q_change"] < alpha
    out["model"] = np.where(out["detected"], out["model_bic"], "constant")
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
