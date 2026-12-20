"""Reliability of within-person change (R_c) versus of between-person differences (R_1F).

The reliability curve, fingerprinting and the ICC all reward a measure for
keeping people in the same place, and so count genuine movement within a
person as error. A measure built to track change (a state) should fail them,
and a measure built to separate people (a trait) should pass them while being
useless for tracking anyone. Generalizability theory asks the two questions
separately from one variance decomposition,

    y(person, session, element) = mu + p + ps + c + pc + e,

where ``ps`` is the person x session effect (the whole profile moving
together on one occasion: genuine change), ``p`` the person's stable level and
``pc`` their stable profile shape. Over k elements

    R_c  = var(ps) / (var(ps) + var(e)/k)
    R_1F = (var(p) + var(pc)/k) / (var(p) + var(pc)/k + var(e)/k).

The elements are channels or edges for a map source and items for a feature
profile, which is the classic persons x days x items design for daily-diary
scales. Change is only separable from error because several elements
measure the same occasion: a single scalar feature cannot give R_c.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from wnirs.analysis import gtheory as _gtheory

from ..core import Study
from ._gated import gated_maps
from .data import Source


@dataclass
class GTheoryResult:
    """Variance components and both coefficients for one source.

    ``Rc``/``R1F`` are over all ``n_elements``; read ``Rc_single``/
    ``R1F_single`` (one element) first, because both coefficients divide the
    residual by k and saturate towards 1 as elements are pooled, whatever the
    measure does. ``R1F`` is NaN with one subject: not estimable is not low.
    """
    components: pd.DataFrame
    Rc: float
    R1F: float
    Rc_single: float
    R1F_single: float
    projection: pd.DataFrame
    n_subjects: int
    n_sessions: int
    n_elements: int
    note: str


def gtheory(study: Study, source: Source, *, task: str | None = None, max_elements: int = 500,
            rng: np.random.Generator | int = 0, override: bool = False) -> GTheoryResult:
    """Variance decomposition of a multi-element source and its R_c / R_1F.

    Parameters
    ----------
    source : maps key or sequence of at least two feature names
        Elements must measure the same occasion: channels of one map, items of
        one scale.
    max_elements : int
        Random subsample of elements for speed; changes precision, not the
        estimand.

    Returns
    -------
    GTheoryResult
        ``components``: component, variance, pct; ``projection``: k, Rc, R1F.
    """
    maps, labels, _ = gated_maps(study, source, "gtheory", task=task, override=override)
    if len(labels) < 2:
        raise ValueError("R_c separates occasion-level change from error by comparing several elements of the "
                         "same occasion; one element confounds the two. Give a map or two or more features.")
    g = _gtheory(maps, max_elements=max_elements, rng=rng)[0]
    comp = pd.DataFrame({"component": list(g.var), "variance": list(g.var.values()),
                         "pct": [g.pct[k] for k in g.var]})
    note = ("R_1F not estimable: one subject has no between-person variance." if g.n_subjects < 2
            else f"{g.n_subjects} subjects, {g.n_sessions} sessions, {g.n_elements} elements.")
    return GTheoryResult(comp, g.Rc, g.R1F, g.Rc_single, g.R1F_single, g.projection, g.n_subjects,
                         g.n_sessions, g.n_elements, note)
