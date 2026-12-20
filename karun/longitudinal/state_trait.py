"""How much of a feature is state (who you are today) and how much trait (who you are)?

The between/within decomposition of a feature's variance,

    y(i,t) = mu + u_i + e(i,t),   var(u) = trait,  var(e) = state,

is the first question to ask of any intensive-longitudinal measure. A
feature that is mostly state (high ``pct_within``, low ICC) is a candidate
for within-person coupling and change detection and a poor marker of
individual differences; a mostly-trait feature is the reverse. The
variances come from a REML random-intercept model, which handles unequal
session counts; raw descriptive SDs are reported alongside.

Within a person, "state" as estimated here still contains slow drift and
condition (phase) effects. ``by_subject`` splits each person's variance
further into trend, condition and residual state with
:func:`wnirs.analysis.state_trait`, and the lag-1 autocorrelation of the
residual says whether what is left really is occasion-specific.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from wnirs.analysis import state_trait as _state_trait

from ..core import Study
from ._gated import gated_table
from .data import Source
from .mixed import fit_named

BY_MEASURE = ["element", "n_subjects", "n_obs", "median_sessions", "mean", "sd_within", "sd_between", "icc",
              "pct_within", "sd_within_raw", "sd_person_means"]
SUBJECT_RENAME = {"Subject": "subject", "Measure": "element", "nSessions": "n_sessions", "TraitLevel": "level",
                  "PctTrend": "pct_trend", "PctCondition": "pct_condition", "PctState": "pct_state",
                  "SDState": "sd_state", "AR1": "ar1", "SessionsFor": "sessions_for_target",
                  "Target": "target", "Conditions": "conditions"}


@dataclass
class StateTrait:
    """``by_measure``: pooled decomposition; ``by_subject``: each person's own split (8+ sessions)."""
    by_measure: pd.DataFrame
    by_subject: pd.DataFrame


def state_trait(study: Study, source: Source, *, task: str | None = None, min_subject_sessions: int = 8,
                override: bool = False) -> StateTrait:
    """Within- versus between-person variance of each element of ``source``.

    Refused with one person, where between-person variance does not exist
    and every bit of variance would be called "state".

    Returns
    -------
    StateTrait
        ``by_measure`` columns: element, n_subjects, n_obs, median_sessions,
        mean, sd_within, sd_between (REML), icc = trait / (trait + state),
        pct_within = 100 * state / total, sd_within_raw (pooled SD around
        person means), sd_person_means. ``by_subject``: level, pct_trend,
        pct_condition (phase), pct_state, sd_state, ar1 of the detrended
        residual, sessions_for_target.
    """
    T, _ = gated_table(study, source, "state_trait", task=task, override=override)
    rows = []
    for el, g in T.groupby("element", sort=False):
        if g["subject"].nunique() < 2:
            continue
        fit = fit_named(g, "value", [], group="subject")
        vb, vw = fit.variance("subject"), fit.sigma2
        dev = g["value"] - g.groupby("subject")["value"].transform("mean")
        dof = len(g) - g["subject"].nunique()
        means = g.groupby("subject")["value"].mean()
        rows.append([el, g["subject"].nunique(), len(g), g.groupby("subject").size().median(),
                     fit.coef("intercept")["estimate"], np.sqrt(vw), np.sqrt(vb), vb / (vb + vw),
                     100 * vw / (vb + vw), np.sqrt((dev**2).sum() / dof) if dof > 0 else np.nan,
                     means.std(ddof=1)])
    by_measure = pd.DataFrame(rows, columns=BY_MEASURE)
    return StateTrait(by_measure, _by_subject(T, min_subject_sessions))


def _by_subject(T: pd.DataFrame, min_obs: int) -> pd.DataFrame:
    L = pd.DataFrame({"Subject": T["subject"], "SessionNo": T["order"], "Measure": T["element"],
                      "Value": T["value"], "Condition": T["phase"].astype(object).where(T["phase"].notna())})
    L = L[np.isfinite(L["SessionNo"].to_numpy(float))]
    try:
        V, _ = _state_trait(L, min_obs=min_obs)
    except ValueError:
        return pd.DataFrame(columns=list(SUBJECT_RENAME.values()))
    return V.rename(columns=SUBJECT_RENAME)
