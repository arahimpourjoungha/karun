"""Reliability of a person's map, identification of people, and test-retest ICC.

Thin, design-gated wrappers around :func:`wnirs.analysis.reliability` that
accept any session-level source in a :class:`~precisionwear.Study`: an fNIRS
channel map, an EEG connectivity matrix, or a profile of EMA items or
wristband summaries.

All three ask whether a measure tells PEOPLE apart (or reproduces one
person's pattern), so they count genuine within-person change as error. For
the reliability of change itself use :func:`~precisionwear.longitudinal.gtheory`.
"""
from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from wnirs.analysis import Fingerprint, reliability

from ..core import Study
from ..design import check
from ..design.shape import DataShape
from ._gated import gated_maps
from .data import Source, sessions_frame

CURVE_RENAME = {"Subject": "subject", "Task": "task", "nSessions": "k", "meanR": "r", "sdR": "r_sd",
                "ciLo": "r_lo", "ciHi": "r_hi", "nIter": "n_splits", "nChannels": "n_elements",
                "meanOverlap": "overlap", "nReference": "n_reference", "nullMean": "null_r",
                "nullLo": "null_lo", "nullHi": "null_hi", "pPerm": "p_perm"}
ICC_RENAME = {"Task": "task", "nSessions": "k", "ICC": "icc", "sdICC": "icc_sd", "iqrLo": "icc_q25",
              "iqrHi": "icc_q75"}


def reliability_curve(study: Study, source: Source, *, task: str | None = None,
                      null: Literal["auto", "between", "none"] = "auto", n_iter: int = 500,
                      max_sessions: int | None = None, kind: Literal["pearson", "spearman"] = "pearson",
                      common_only: bool | float = True, rng: np.random.Generator | int | None = None,
                      override: bool = False) -> pd.DataFrame:
    """How similar is a k-session average of a person's map to their reference map, for each k?

    Each subject's sessions are split at random into a fixed reference half
    and the rest; k of the rest are averaged and correlated with the
    reference (``n_iter`` splits per k). The curve rises with k when a person
    has a stable map buried in session noise; its plateau is how reliable the
    map can get, and where it gets there is how many sessions to collect
    (see :func:`plan_sessions`).

    A high r alone does not show a *person-specific* map: maps that share a
    common structure across everybody correlate highly between people too.
    The between-person null (``null='between'``; the default when the study
    has other people) correlates the same reference with k sessions of OTHER
    people, and ``p_perm`` is the share of null correlations at or above the
    observed mean. It needs at least two subjects and is refused otherwise.

    Returns
    -------
    DataFrame
        subject, task, k, r (mean over splits), r_sd, r_lo/r_hi (2.5/97.5th
        percentiles), n_splits, n_elements, overlap (sessions shared with the
        reference once the non-reference ones run out -- r is inflated
        there), n_reference, null_r, null_lo, null_hi, p_perm.
    """
    maps, _, _ = gated_maps(study, source, "reliability_curve", task=task, override=override)
    if null == "auto":
        null = "between" if check(study, "reliability_null",
                                  shape=DataShape.from_table(sessions_frame(maps, study))) else "none"
    elif null == "between":
        gated_maps(study, source, "reliability_null", task=task, override=override)
    elif null != "none":
        raise ValueError(f"null must be 'auto', 'between' or 'none', not {null!r}.")
    res = reliability(maps, analyses=("curve",), n_iter=n_iter, max_sessions=max_sessions, kind=kind,
                      common_only=common_only, null_between=null == "between", rng=rng)
    return res.curve.rename(columns=CURVE_RENAME)


def fingerprint(study: Study, source: Source, *, task: str | None = None, n_perm: int = 2000,
                kind: Literal["pearson", "spearman"] = "pearson", common_only: bool | float = True,
                rng: np.random.Generator | int | None = None, override: bool = False) -> Fingerprint:
    """Can a person be picked out from one session among everybody's sessions?

    Every session's nearest neighbour (highest correlation) is found among
    all OTHER sessions of the same task; a hit is a neighbour from the same
    person. Chance is not 1/(n_subjects - 1): the candidate pool is sessions,
    not people, so chance is the share of each session's candidates that
    belong to the same person (3/7 with two people of four sessions each).
    The p value permutes subject labels, which keeps the similarity structure
    and destroys only identity.

    Refused for a single person, where every neighbour is trivially "the same
    person" and accuracy is 100% against a chance of 100%. Overriding the
    gate does not change that: the underlying routine refuses as well.

    Returns
    -------
    wnirs.analysis.Fingerprint
        similarity matrix, within/between similarities, separation (d'),
        id_accuracy, chance, pval.
    """
    maps, _, _ = gated_maps(study, source, "fingerprint", task=task, override=override)
    return reliability(maps, analyses=("fingerprint",), n_perm=n_perm, kind=kind, common_only=common_only,
                       rng=rng).fingerprint


def icc_curve(study: Study, source: Source, *, task: str | None = None, max_sessions: int | None = None,
              common_only: bool | float = True, rng: np.random.Generator | int | None = None,
              override: bool = False) -> pd.DataFrame:
    """Test-retest ICC(2,1) of a k-session average, against k.

    Subjects are the targets: each subject's sessions are split into two
    disjoint k-session averages, and the ICC per element asks whether
    subjects keep their rank order across the two. It is computed directly at
    each k rather than extrapolated with Spearman-Brown. Needs three people
    (an ICC across two targets is a single difference).

    Returns
    -------
    DataFrame
        task, k, icc (median over elements, averaged over random splits),
        icc_sd, icc_q25, icc_q75.
    """
    maps, _, _ = gated_maps(study, source, "icc_curve", task=task, override=override)
    return reliability(maps, analyses=("icc",), max_sessions=max_sessions, common_only=common_only,
                       rng=rng).icc.rename(columns=ICC_RENAME)
