"""Paired session-level observations of two features, with person-mean centring."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from ..core import Study
from ..design import Check, DataShape, require
from ..longitudinal.data import feature_wide, resolve_features

SESSION_COVARIATES = ("order",)


def paired(study: Study, x: str, y: str, analysis: str, *, covariates: Sequence[str] = (),
           task: str | None = None, override: bool = False) -> tuple[pd.DataFrame, Check]:
    """Sessions where ``x``, ``y`` and every covariate are finite, gated for ``analysis``.

    Returns a table with subject, session, order, phase, start, arm, ``x``,
    ``y`` and one column per covariate (named as given), restricted to the
    subjects the gate deems eligible.
    """
    fx, fy = resolve_features(study, x)[0], resolve_features(study, y)[0]
    if fx == fy:
        raise ValueError(f"x and y are the same feature ({fx}).")
    feats = [c for c in covariates if c not in SESSION_COVARIATES]
    labels = [fx, fy, *resolve_features(study, feats)] if feats else [fx, fy]
    W = feature_wide(study, labels, task=task)
    P = W.rename(columns={fx: "x", fy: "y"})
    for c, lab in zip(feats, labels[2:]):
        P[c] = W[lab]
    need = ["x", "y", *covariates]
    P = P[np.all(np.isfinite(P[need].to_numpy(float)), axis=1)].reset_index(drop=True)
    c = require(study, analysis, shape=DataShape.from_table(P), override=override)
    if c.ok and c.skipped:
        P = P[P["subject"].isin(c.eligible)].reset_index(drop=True)
    P.attrs.update(x=fx, y=fy)
    return P, c


def centre(P: pd.DataFrame, col: str, by: Sequence[str] = ("subject",)) -> tuple[pd.Series, pd.Series]:
    """Within (deviation from the group's own mean) and between (group mean, grand-centred) parts of ``col``.

    The between part is centred on the mean of the person means, not the
    observation mean, so that people with more sessions do not shift its zero.
    """
    g = P.groupby(list(by))[col]
    m = g.transform("mean")
    person_means = P.groupby(list(by))[col].mean()
    return P[col] - m, m - person_means.mean()
