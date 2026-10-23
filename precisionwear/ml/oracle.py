"""The predictability ceiling of a simulated study, from its planted latent dynamics.

On simulated data the best possible forecast of tomorrow's latent state is
known: with ``e_t = A e_{t-1} + eta_t`` and the treatment shift fixed by the
schedule, ``E[z_t | past] = (A e_{t-1}) / sd + shift * treated_t``.
:func:`oracle_dataset` turns that expectation into a predictor (lag 1: it uses
only the true state of the day before and the schedule). Evaluated with the
same protocol as the learned models, typically ``IdiographicLinear(
modalities=("oracle",))`` under ``within``, it gives the skill a model would
reach if it knew the latent states exactly; the remaining error is the
innovation plus the EMA measurement noise, which no model can remove.

The ceiling is approximate in two ways, both small: the oracle's mapping from
latent state to the observed EMA scale is estimated (two parameters per
person), and the ordinal coarsening of EMA items makes that mapping slightly
non-linear.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from .dataset import Dataset

ORACLE = "oracle"


def expected_states(truth) -> pd.DataFrame:
    """``E[z_t | z_{t-1}, schedule]`` per subject and day, one ``<state>`` column each.

    ``truth`` is a :class:`precisionwear.simulate.GroundTruth`.
    """
    names = list(truth.states)
    shift = np.asarray(truth.config.states.intervention_shift, float)
    frames = []
    for s, g in truth.daily.groupby("subject", sort=False):
        g = g.sort_values("day")
        dyn = truth.dynamics[str(s)]
        tr = g["treated"].to_numpy(float)[:, None]
        e = g[names].to_numpy(float) - dyn.mu - shift * dyn.sd * tr
        ez = np.full_like(e, np.nan)
        ez[1:] = (e[:-1] @ dyn.A.T) / dyn.sd + shift * tr[1:]
        frames.append(pd.DataFrame(ez, columns=names).assign(subject=str(s), date=g["date"].to_numpy()))
    return pd.concat(frames, ignore_index=True)


def oracle_dataset(ds: Dataset, truth, states: Sequence[str]) -> Dataset:
    """``ds`` with one ``oracle:<state>[lag1]`` feature per state added.

    Restrict a model to ``modalities=("oracle",)`` for the ceiling, or keep
    the other features to check that nothing beats it (a model that does is
    leaking or overfitting the evaluation).
    """
    unknown = set(states) - set(truth.states)
    if unknown:
        raise KeyError(f"unknown state(s) {sorted(unknown)}; the simulation has {list(truth.states)}")
    ez = expected_states(truth)
    rows = ds.rows.assign(date=pd.to_datetime(ds.rows["date"]).dt.normalize(), subject=ds.rows.subject.astype(str))
    ez["date"] = pd.to_datetime(ez["date"]).dt.normalize()
    m = rows[["subject", "date"]].merge(ez, on=["subject", "date"], how="left")
    if m[list(states)].isna().all().any():
        raise ValueError("no dataset row matched the simulated days; is this the study the truth belongs to?")
    out = ds
    for k in states:
        out = out.add_feature(f"{ORACLE}:{k}[lag1]", m[k].to_numpy(float), modality=ORACLE, lag=1)
    return out
