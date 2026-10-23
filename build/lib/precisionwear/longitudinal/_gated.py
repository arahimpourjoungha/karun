"""Fetch an analysis's data and pass it through the design gate in one step."""
from __future__ import annotations

from wnirs.analysis import SessionMeasure

from ..core import Study
from ..design import Check, DataShape, require
from .data import Source, long_table, session_measures, sessions_frame


def gated_maps(study: Study, source: Source, analysis: str, *, task: str | None = None,
               override: bool = False) -> tuple[list[SessionMeasure], list[str], Check]:
    """Session maps of ``source`` restricted to the subjects ``analysis`` may use."""
    maps, labels = session_measures(study, source, task=task)
    c = require(study, analysis, shape=DataShape.from_table(sessions_frame(maps, study)), override=override)
    if c.ok and c.skipped:
        keep = set(c.eligible)
        maps = [m for m in maps if m.subject in keep]
    return maps, labels, c


def gated_table(study: Study, source: Source, analysis: str, *, task: str | None = None,
                override: bool = False):
    """Long table of ``source`` restricted to the subjects ``analysis`` may use."""
    T = long_table(study, source, task=task)
    c = require(study, analysis, shape=DataShape.from_table(T), override=override)
    if c.ok and c.skipped:
        T = T[T["subject"].isin(c.eligible)].reset_index(drop=True)
    return T, c
