"""Treatment - baseline maps per person and task, ready to draw.

A map cell is an average over sessions, and channels drop out of individual
sessions (quality control, motion). A channel that survived QC in one
treatment session would otherwise be drawn with the same weight as one
averaged over fifteen, so a channel is drawn in a person's map only if it has
at least ``min_channel_sessions`` finite values in *each* arm. Maps of one task
also share one colour scale: per-panel scaling makes a cell with almost no
signal look as strong as one with a real response, which is the comparison
the maps exist to support.

These functions return data, not figures; :mod:`precisionwear.viz` or any
plotting code draws them.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats

from wnirs.analysis import fdr_bh
from wnirs.analysis.sessions import stack, upper_triangle

from ..core import Study
from ._common import Labels, labels

MAP_COLUMNS = ["subject", "task", "element", "i", "j", "baseline", "treatment", "difference", "n_baseline",
               "n_treatment", "drawn", "t", "p", "q"]


@dataclass
class PhaseMaps:
    """Per-element arm means and differences, plus one display scale per task.

    Attributes
    ----------
    maps : DataFrame
        subject (and ``"pooled"``: the unweighted mean of the subjects' maps),
        task, element (0-based; for connectivity matrices ``i`` and ``j`` give
        the channel pair), baseline, treatment, difference, n_baseline and
        n_treatment (sessions; for ``pooled``, subjects), drawn, and a Welch
        t, p and q (BH across the drawn elements of that subject and task).
        Undrawn elements carry NaN means.
    scale : DataFrame
        task, limit: a symmetric colour limit per task, the ``percentile`` of
        absolute values over every drawn panel of that task.
    """
    maps: pd.DataFrame
    scale: pd.DataFrame


def phase_maps(study: Study, modality: str, measure: str, *, tasks: Sequence[str] | None = None,
               baseline: Labels = "baseline", treatment: Labels = "treatment", min_sessions: int = 2,
               min_channel_sessions: int = 3, percentile: float = 98.0,
               scale_from: Sequence[str] = ("baseline", "treatment", "difference")) -> PhaseMaps:
    """Treatment - baseline maps from ``study.maps[(modality, task, measure)]``.

    What it can conclude: where, descriptively, a person's treatment sessions
    differ from their baseline sessions. The difference column is a
    difference of averages, not a test: a channel can look strongly different
    because one arm has three sessions and the other fifteen, and picking the
    most extreme channel from the map and then showing it differs is circular.
    The Welch p and q are there to say how surprising the largest differences
    are once the number of channels is accounted for. The time confound of
    blocked phases applies to every element.

    Parameters
    ----------
    min_sessions : int
        A subject x task gets a map only with this many sessions in each arm.
    min_channel_sessions : int
        An element is drawn only with this many finite values in each arm.
    percentile : float
        Of ``|value|`` over the panels in ``scale_from``, for the shared limit.
    """
    base, trt = labels(baseline), labels(treatment)
    phase = (study.sessions.drop_duplicates(["subject", "session"])
             .set_index(["subject", "session"])["phase"].astype(str))
    keys = [k for k in study.maps if k[0] == modality and k[2] == measure and (tasks is None or k[1] in tasks)]
    if not keys:
        raise KeyError(f"No maps for modality {modality!r}, measure {measure!r}; available: {sorted(study.maps)}.")
    frames = []
    for _, task, _ in sorted(keys):
        st = stack(study.maps[(modality, task, measure)])
        ph = np.array([phase.get((s, n), "") for s, n in zip(st.subject, st.session)])
        if st.is_matrix:
            n_ch = int(round((1 + np.sqrt(1 + 8 * st.V.shape[0])) / 2))
            i, j = upper_triangle(n_ch)
        else:
            i = np.arange(st.V.shape[0])
            j = np.full(st.V.shape[0], -1)
        for sb in np.unique(st.subject):
            B = st.V[:, (st.subject == sb) & np.isin(ph, base)]
            T = st.V[:, (st.subject == sb) & np.isin(ph, trt)]
            if min(B.shape[1], T.shape[1]) < min_sessions:
                continue
            frames.append(_one_map(B, T, min_channel_sessions).assign(subject=sb, task=task, i=i, j=j))
    if not frames:
        raise ValueError(f"No subject has {min_sessions}+ mapped sessions in both arms.")
    M = pd.concat(frames, ignore_index=True)
    pooled = (M[M["drawn"]].groupby(["task", "element", "i", "j"], as_index=False)
              .agg(baseline=("baseline", "mean"), treatment=("treatment", "mean"),
                   difference=("difference", "mean"), n_baseline=("subject", "size"))
              .assign(subject="pooled", drawn=True))
    pooled["n_treatment"] = pooled["n_baseline"]
    M = pd.concat([M, pooled], ignore_index=True)[MAP_COLUMNS]
    scale = (M[M["drawn"]].melt(id_vars="task", value_vars=list(scale_from))
             .groupby("task")["value"].apply(lambda v: float(np.nanpercentile(np.abs(v), percentile)))
             .rename("limit").reset_index())
    return PhaseMaps(M, scale)


def _one_map(B: np.ndarray, T: np.ndarray, min_n: int) -> pd.DataFrame:
    nb, nt = np.isfinite(B).sum(axis=1), np.isfinite(T).sum(axis=1)
    drawn = (nb >= min_n) & (nt >= min_n)
    mb = np.where(drawn, np.nansum(B, axis=1) / np.maximum(nb, 1), np.nan)
    mt = np.where(drawn, np.nansum(T, axis=1) / np.maximum(nt, 1), np.nan)
    testable = drawn & (nb >= 2) & (nt >= 2)
    t, p = np.full(B.shape[0], np.nan), np.full(B.shape[0], np.nan)
    if testable.any():
        r = stats.ttest_ind(T[testable], B[testable], axis=1, equal_var=False, nan_policy="omit")
        t[testable], p[testable] = np.asarray(r.statistic), np.asarray(r.pvalue)
    return pd.DataFrame(dict(element=np.arange(B.shape[0]), baseline=mb, treatment=mt, difference=mt - mb,
                             n_baseline=nb, n_treatment=nt, drawn=drawn, t=t, p=p, q=fdr_bh(p)))
