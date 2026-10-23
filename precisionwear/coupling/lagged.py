"""Does one feature lead another across sessions?

Lag k pairs ``x`` at session t with ``y`` at session t + k within each
person; k > 0 asks whether x leads y, k < 0 whether y leads x, k = 0 is
same-session coupling. A pair is formed only when the second session is
*exactly* k steps later. With a missing session the naive shift-by-one pairs
session 2 with session 4 and calls it lag 1; here that pair is lag 2, and
lag 1 for session 2 simply does not exist.

The step is session order (``time='order'``; gaps in the order are gaps) or
the calendar day (``time='start'``; several sessions on one day are averaged
per feature first).

The coupling at each lag is a repeated-measures correlation, so stable
between-person differences contribute nothing. Lagged correlations of
autocorrelated series are not causal evidence: if x and y are both slow
and coupled at lag 0, they will also correlate at neighbouring lags. Read the
profile over k, not one lag in isolation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from wnirs.analysis import fdr_bh, rmcorr

from ..conventions import TimeAxis, check_time_axis
from ..core import Study
from ..design import DataShape, require
from ..longitudinal.data import feature_wide, resolve_features


def lagged_coupling(study: Study, x: str, y: str, *, max_lag: int = 3, time: TimeAxis = "order",
                    task: str | None = None, override: bool = False) -> pd.DataFrame:
    """Within-person correlation of ``x`` at t with ``y`` at t + k, for k = -max_lag..max_lag.

    Returns
    -------
    DataFrame
        lag, n_pairs, n_subjects, r, p, q (BH across lags).
    """
    fx, fy = resolve_features(study, x)[0], resolve_features(study, y)[0]
    W = feature_wide(study, [fx, fy], task=task)
    require(study, "lagged_coupling", shape=DataShape.from_table(W), override=override)
    W = W.assign(step=_step(W, time))
    X = _series(W, fx, "x")
    Y = _series(W, fy, "y")
    rows = []
    for k in range(-max_lag, max_lag + 1):
        M = X.assign(step=X["step"] + k).merge(Y, on=["subject", "step"], how="inner")
        rc = rmcorr(M["x"].to_numpy(float), M["y"].to_numpy(float), M["subject"].to_numpy())
        rows.append([k, len(M), M["subject"].nunique(), rc.r, rc.p])
    out = pd.DataFrame(rows, columns=["lag", "n_pairs", "n_subjects", "r", "p"])
    out["q"] = fdr_bh(out["p"].to_numpy())
    out.attrs.update(x=fx, y=fy, time=time)
    return out


def _step(W: pd.DataFrame, time: TimeAxis) -> pd.Series:
    if check_time_axis(time) == "order":
        return pd.to_numeric(W["order"], errors="coerce")
    day = pd.to_datetime(W["start"]).dt.normalize()
    return (day - day.groupby(W["subject"]).transform("min")).dt.days.astype(float)


def _series(W: pd.DataFrame, label: str, name: str) -> pd.DataFrame:
    s = W[["subject", "step", label]].rename(columns={label: name})
    s = s[np.isfinite(s[name].to_numpy(float)) & np.isfinite(s["step"].to_numpy(float))]
    return s.groupby(["subject", "step"], as_index=False)[name].mean()
