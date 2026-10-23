"""EZ-diffusion parameters per session, as Study features.

Accuracy and mean RT confound ability with caution: a person who slows down
to be careful looks better on one and worse on the other. The EZ-diffusion
model (:func:`wnirs.analysis.ezddm`) separates them per session into drift
rate ``v`` (speed of evidence accumulation), boundary separation ``a``
(caution) and non-decision time ``ter``. That is often the more interpretable
behavioural outcome for an intervention: a stimulant might raise drift, a
behavioural therapy might change caution.
"""
from __future__ import annotations

import warnings
from typing import Sequence

import pandas as pd

from wnirs.analysis import ezddm

from ..errors import PrecisionwearWarning


class CeilingWarning(PrecisionwearWarning):
    """Most sessions of a task are at ceiling accuracy, so drift rate is a lower bound."""


DDM_MEASURES = ("ddm_v", "ddm_a", "ddm_ter", "ddm_pc", "ddm_edge_corrected", "ddm_n_trials")


def ddm_features(trials: pd.DataFrame, *, rt: str = "rt", correct: str = "correct", rt_scale: float = 1.0,
                 tasks: Sequence[str] | None = None, s: float = 0.1, min_trials: int = 10,
                 rt_range: tuple[float, float] = (0.15, 5.0), modality: str = "behaviour",
                 ceiling_fraction: float = 0.5) -> pd.DataFrame:
    """Trial tables -> one EZ-diffusion fit per subject x session x task, as long features.

    Add the result with ``study.add_features(ddm_features(trials))``.

    What it can conclude: per-session drift, caution and non-decision time
    under the diffusion model's assumptions. What it cannot: the model
    describes two-choice tasks with a response on every trial. Go/no-go and
    n-back variants where most trials need no response are not two-choice
    decisions, and their parameters are not interpretable; restrict ``tasks``
    to the two-choice ones. At ceiling accuracy EZ applies an edge correction
    and the drift rate becomes a lower bound; ``ddm_edge_corrected`` records
    this per session and a :class:`CeilingWarning` is raised when more than
    ``ceiling_fraction`` of a task's sessions needed it.

    Parameters
    ----------
    trials : DataFrame
        One row per trial with subject, session, task (optional; ``"all"``),
        an RT column and a correct column (bool or 0/1).
    rt_scale : float
        Multiplies RTs into seconds (0.001 for milliseconds).
    s, min_trials, rt_range
        Passed to :func:`wnirs.analysis.ezddm`; ``rt_range`` is in seconds.

    Returns
    -------
    DataFrame
        Long features (subject, session, task, modality, measure, value) with
        measures ddm_v, ddm_a, ddm_ter, ddm_pc, ddm_edge_corrected (0/1) and
        ddm_n_trials.
    """
    need = {"subject", "session", rt, correct}
    if missing := need - set(trials.columns):
        raise ValueError(f"trial table is missing {sorted(missing)}.")
    T = trials.assign(task=trials["task"] if "task" in trials else "all")
    if tasks is not None:
        T = T[T["task"].isin(tasks)]
    rows = []
    for (sb, ses, tk), q in T.groupby(["subject", "session", "task"], sort=True):
        fit = ezddm(q[rt].to_numpy(float) * rt_scale, q[correct].to_numpy(bool), s=s, min_trials=min_trials,
                    rt_range=rt_range)
        values = (fit.v, fit.a, fit.ter, fit.pc, float(fit.edge_corrected), float(fit.n))
        rows += [dict(subject=str(sb), session=str(ses), task=str(tk), modality=modality, measure=m, value=v)
                 for m, v in zip(DDM_MEASURES, values)]
    if not rows:
        raise ValueError("No trials left after filtering by task.")
    out = pd.DataFrame(rows)
    edge = out[out["measure"] == "ddm_edge_corrected"].groupby("task")["value"].mean()
    for tk, frac in edge[edge > ceiling_fraction].items():
        warnings.warn(f"{frac:.0%} of {tk!r} sessions are at ceiling accuracy and edge corrected; their drift "
                      f"rates are lower bounds, and boundary and non-decision time carry more information.",
                      CeilingWarning, stacklevel=2)
    return out
