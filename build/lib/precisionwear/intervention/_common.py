"""Tables and small statistics shared by the intervention analyses.

Every intervention analysis starts from the same view of a :class:`~precisionwear.Study`:
one row per subject x session x feature, carrying the session's arm (baseline
or treatment, from ``sessions.phase``) and its position in time. Sessions whose
phase is neither arm (a wash-out, a screening visit) are left out rather than
being forced into one of the two.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats

from ..conventions import TimeAxis, check_time_axis
from ..core import Study
from ..design import DesignError
from ..errors import PrecisionwearWarning

FEATURE = ["modality", "task", "measure"]
Labels = str | Sequence[str]


class TimeConfoundWarning(PrecisionwearWarning):
    """The design cannot tell a treatment effect from change over time."""


class UnidentifiedEffectError(DesignError):
    """The requested effect is not identified by this study's design."""


def labels(x: Labels) -> tuple[str, ...]:
    return (x,) if isinstance(x, str) else tuple(map(str, x))


def session_arms(study: Study, baseline: Labels = "baseline", treatment: Labels = "treatment",
                 *, time: TimeAxis = "order") -> pd.DataFrame:
    """One row per subject x session in either arm: subject, session, phase, treated, time.

    ``time`` is the session's ``order`` (its rank within the subject) or, with
    ``time="start"``, days since that subject's first session, which is the
    right axis when sessions are irregularly spaced and drift is a function of
    elapsed time rather than of the number of sessions.
    """
    base, trt = labels(baseline), labels(treatment)
    if set(base) & set(trt):
        raise ValueError(f"A phase label cannot be both baseline and treatment: {sorted(set(base) & set(trt))}.")
    s = study.sessions.drop_duplicates(["subject", "session"]).copy()
    if not len(s):
        raise ValueError("The study has no sessions table; phase and time come from it.")
    s["phase"] = s["phase"].astype(str)
    s = s[s["phase"].isin(base + trt)]
    if not len(s):
        raise ValueError(f"No session has phase in {base + trt}; phases present: "
                         f"{sorted(study.sessions['phase'].astype(str).unique())}.")
    if check_time_axis(time) == "order":
        s["time"] = pd.to_numeric(s["order"], errors="coerce")
    else:
        first = study.sessions.groupby("subject")["start"].transform("min")
        days = (study.sessions["start"] - first).dt.total_seconds() / 86400.0
        s["time"] = days.reindex(s.index)
    if s["time"].isna().any():
        raise ValueError(f"Some sessions have no {time!r}; time is needed to order them and to model drift.")
    s["treated"] = s["phase"].isin(trt)
    return (s[["subject", "session", "phase", "treated", "time"]]
            .sort_values(["subject", "time"], kind="stable").reset_index(drop=True))


def feature_table(study: Study, baseline: Labels = "baseline", treatment: Labels = "treatment", *,
                  modalities: Sequence[str] | None = None, measures: Sequence[str] | None = None,
                  tasks: Sequence[str] | None = None, time: TimeAxis = "order") -> pd.DataFrame:
    """Features joined to their session's arm and time.

    ``measures`` matches either the bare measure name or ``"modality:measure"``,
    as :meth:`Study.wide` does. Repeated values of one feature in one session
    are averaged. Returns subject, session, phase, treated, time, modality,
    task, measure, value, sorted by subject, feature and time.
    """
    f = study.features
    if modalities is not None:
        f = f[f["modality"].isin(modalities)]
    if measures is not None:
        f = f[f["measure"].isin(measures) | (f["modality"] + ":" + f["measure"]).isin(measures)]
    if tasks is not None:
        f = f[f["task"].isin(tasks)]
    f = f.dropna(subset=["value"])
    if not len(f):
        raise ValueError("No features match the requested modalities/measures/tasks.")
    f = f.groupby(["subject", "session", *FEATURE], as_index=False)["value"].mean()
    out = f.merge(session_arms(study, baseline, treatment, time=time), on=["subject", "session"], how="inner")
    if not len(out):
        raise ValueError("No feature belongs to a baseline or treatment session.")
    cols = ["subject", "session", "phase", "treated", "time", *FEATURE, "value"]
    return out[cols].sort_values(["subject", *FEATURE, "time"], kind="stable").reset_index(drop=True)


def ols(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Least-squares coefficients, their standard errors and residual df."""
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    df = X.shape[0] - X.shape[1]
    resid = y - X @ beta
    s2 = resid @ resid / df if df > 0 else np.nan
    cov = s2 * np.linalg.pinv(X.T @ X)
    return beta, np.sqrt(np.diag(cov)), df


def t_two_sided(t, df) -> np.ndarray:
    return 2.0 * stats.t.sf(np.abs(t), df)
