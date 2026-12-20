"""Early response: do the first few treatment sessions already differ from baseline?

A practical question in precision intervention studies is whether one or two
sessions after the switch can show that a person is responding. Testing many
features on the first W sessions will always find some that moved; the
question is whether more moved than move at any arbitrary point of an
untreated stretch. The baseline phase supplies that comparison: every
position inside it can be treated as a *pseudo-switch*, and the number of
features that "rise" there is the count ordinary session-to-session variation
produces.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from wnirs.analysis import fdr_bh

from ..core import Study
from ._common import Labels, TimeAxis, feature_table

FEATURE_COLUMNS = ["subject", "modality", "task", "measure", "window", "difference", "t", "p", "q",
                   "glass_early", "glass_later"]
SUMMARY_COLUMNS = ["subject", "modality", "task", "window", "n_features", "n_rise_p", "n_rise_q",
                   "expected_by_chance", "n_pseudo", "pseudo_median", "pseudo_max", "p_vs_pseudo",
                   "first_early_time", "last_early_time", "median_glass_early", "median_glass_later"]


@dataclass
class EarlyResponse:
    """Per-feature tests and the per-person summary against pseudo-switches."""
    features: pd.DataFrame
    summary: pd.DataFrame


def _nanmean(A: np.ndarray) -> np.ndarray:
    n = np.isfinite(A).sum(axis=1)
    return np.where(n > 0, np.nansum(A, axis=1) / np.maximum(n, 1), np.nan)


def _nansd(A: np.ndarray) -> np.ndarray:
    n = np.isfinite(A).sum(axis=1)
    ss = np.nansum((A - _nanmean(A)[:, None]) ** 2, axis=1)
    return np.where(n > 1, np.sqrt(ss / np.maximum(n - 1, 1)), np.nan)


def _median(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return float(np.median(x)) if x.size else np.nan


def _rise(E: np.ndarray, B: np.ndarray, sign: int, min_baseline: int) -> tuple[np.ndarray, ...]:
    """Window mean against baseline sessions, one-sided, per row (feature).

    ``t = (mean_E - mean_B) / (sd_B * sqrt(1/n_E + 1/n_B))`` on n_B - 1 df.
    Only the baseline SD is used: the window has one or two sessions, too few
    for a variance of its own, and under the null both share it.
    """
    nE, nB = np.isfinite(E).sum(axis=1), np.isfinite(B).sum(axis=1)
    d = _nanmean(E) - _nanmean(B)
    sd = _nansd(B)
    with np.errstate(invalid="ignore", divide="ignore"):
        t = d / (sd * np.sqrt(1 / np.maximum(nE, 1) + 1 / np.maximum(nB, 1)))
    p = stats.t.sf(sign * t, np.maximum(nB - 1, 1))
    bad = (nE < 1) | (nB < min_baseline) | ~np.isfinite(t)
    d, t, p = (np.where(bad, np.nan, v) for v in (d, t, p))
    return d, t, p, sd


def early_response(study: Study, *, baseline: Labels = "baseline", treatment: Labels = "treatment",
                   windows: Sequence[int] = (1, 2), direction: Literal["increase", "decrease"] = "increase",
                   alpha: float = 0.05, min_baseline: int = 3, modalities: Sequence[str] | None = None,
                   measures: Sequence[str] | None = None, tasks: Sequence[str] | None = None,
                   time: TimeAxis = "order") -> EarlyResponse:
    """First ``W`` treatment sessions against baseline, per feature, judged against pseudo-switches.

    For each subject x (modality, task) and each window size W:

    1. Every feature's mean over the first W treatment sessions is tested
       against all baseline sessions (one-sided in ``direction``), with BH-FDR
       across the features of that subject x modality x task.
    2. The count of features with p < ``alpha`` is recomputed at every
       pseudo-switch inside the baseline: the W baseline sessions starting at
       position k against the baseline sessions before k (at least
       ``min_baseline`` of them). ``p_vs_pseudo`` is the rank of the real count
       among the pseudo counts, ``(1 + #(pseudo >= real)) / (n_pseudo + 1)``.
    3. Glass's Δ (difference over the baseline SD) for the early window and for
       the later treatment sessions, to see whether an early change persists.

    What it can conclude: whether more features moved at the switch than at
    untreated positions of the same person's record. What it cannot: the
    pseudo-switch reference is short (a 10-session baseline gives a handful of
    pseudo-switches, so ``p_vs_pseudo`` cannot go below 1/(n_pseudo + 1)),
    pseudo-switches use fewer reference sessions than the real one, and a
    change at the switch is still confounded with whatever else changed then.
    Features are tested as if independent; correlated features make the
    count lumpier but the pseudo-switch comparison inherits the same
    correlation, which is why the count is judged against it rather than
    against ``alpha * n_features``.

    Returns
    -------
    EarlyResponse
        ``features``: subject, modality, task, measure, window, difference, t, p,
        q, glass_early, glass_later. ``summary``: one row per subject x modality
        x task x window with the counts, the pseudo-switch distribution and
        median Glass's Δ.
    """
    sign = 1 if direction == "increase" else -1
    if direction not in ("increase", "decrease"):
        raise ValueError(f"direction must be 'increase' or 'decrease', not {direction!r}.")
    F = feature_table(study, baseline, treatment, modalities=modalities, measures=measures, tasks=tasks,
                      time=time)
    feat_rows, summ_rows = [], []
    for (sb, mod, tk), q in F.groupby(["subject", "modality", "task"], sort=True):
        X = q.pivot_table(index="measure", columns="time", values="value", aggfunc="mean")
        arm = q.drop_duplicates("time").set_index("time")["treated"].reindex(X.columns).to_numpy(bool)
        V, times, names = X.to_numpy(float), X.columns.to_numpy(float), X.index.to_numpy()
        base, trt = np.flatnonzero(~arm), np.flatnonzero(arm)
        B = V[:, base]
        for W in windows:
            if base.size < min_baseline or trt.size < W:
                continue
            early, later = trt[:W], trt[W:]
            d, t, p, sd = _rise(V[:, early], B, sign, min_baseline)
            qv = fdr_bh(p)
            with np.errstate(invalid="ignore", divide="ignore"):
                g_early, g_late = d / sd, (_nanmean(V[:, later]) - _nanmean(B)) / sd
            feat_rows.append(pd.DataFrame(dict(subject=sb, modality=mod, task=tk, measure=names, window=W,
                                               difference=d, t=t, p=p, q=qv, glass_early=g_early,
                                               glass_later=g_late)))
            n_rise = int(np.sum(p < alpha))
            pseudo = np.array([np.sum(_rise(B[:, k:k + W], B[:, :k], sign, min_baseline)[2] < alpha)
                               for k in range(min_baseline, base.size - W + 1)])
            summ_rows.append(dict(
                subject=sb, modality=mod, task=tk, window=W, n_features=int(np.isfinite(p).sum()),
                n_rise_p=n_rise, n_rise_q=int(np.sum(qv < alpha)),
                expected_by_chance=alpha * np.isfinite(p).sum(), n_pseudo=pseudo.size,
                pseudo_median=np.median(pseudo) if pseudo.size else np.nan,
                pseudo_max=pseudo.max() if pseudo.size else np.nan,
                p_vs_pseudo=(1 + np.sum(pseudo >= n_rise)) / (pseudo.size + 1) if pseudo.size else np.nan,
                first_early_time=times[early[0]], last_early_time=times[early[-1]],
                median_glass_early=_median(g_early), median_glass_later=_median(g_late)))
    if not summ_rows:
        raise ValueError(f"No subject has {min_baseline}+ baseline sessions and enough treatment sessions.")
    return EarlyResponse(pd.concat(feat_rows, ignore_index=True)[FEATURE_COLUMNS],
                         pd.DataFrame(summ_rows)[SUMMARY_COLUMNS])
