"""Proposing, editing and reusing the mapping from a file's columns to canonical measures."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Literal

import pandas as pd

from .measures import match_measure
from .presets import (LABEL_ALIASES, SESSION_ALIASES, SUBJECT_ALIASES, TIME_ALIASES, VALUE_ALIASES, BrandPreset,
                      Layout, Target, get_preset)

Role = Literal["time", "subject", "session", "label", "value", "measure", "ignore"]
ROLES = ("time", "subject", "session", "label", "value", "measure", "ignore")
_STRUCTURAL = ("time", "subject", "session", "label", "value")


@dataclass
class ColumnEntry:
    """What one source column (or, in a long file, one measure label) is.

    ``confidence`` records how the guess was made, most trustworthy first:
    ``user``, ``preset``, ``exact``, ``alias``, ``loose``, ``none``. Anything
    left ``ignore`` is not imported.
    """
    source: str
    role: Role = "ignore"
    measure: str | None = None
    scale: float = 1.0
    confidence: str = "none"


@dataclass
class ColumnMapping:
    """An editable column mapping for one export.

    ``columns`` has one entry per file column (per signal file for the ``e4``
    layout); ``labels`` is used by the ``long`` layout and maps each value of
    the label column to a measure. Show :meth:`to_frame`, correct it with
    :meth:`set`, then pass it to :func:`read_wristband`, or save it as a preset
    with :meth:`to_preset` and :func:`save_preset`.
    """
    layout: Layout
    columns: list[ColumnEntry] = field(default_factory=list)
    labels: list[ColumnEntry] = field(default_factory=list)
    preset: str = "generic_wide"

    def to_frame(self) -> pd.DataFrame:
        rows = [{"kind": "column", **vars(e)} for e in self.columns] + \
               [{"kind": "label", **vars(e)} for e in self.labels]
        return pd.DataFrame(rows, columns=["kind", "source", "role", "measure", "scale", "confidence"])

    def set(self, source: str, *, role: Role | None = None, measure: str | None = None,
            scale: float | None = None) -> "ColumnMapping":
        """Correct one entry in place (and return the mapping, for chaining).

        Giving a ``measure`` makes the entry a measure. Giving a structural
        role (``time``, ``subject``...) takes that role away from any other
        column, since a file has one timestamp and one subject column.
        """
        if role is not None and role not in ROLES:
            raise ValueError(f"role must be one of {ROLES}, not {role!r}")
        entry = self._find(source)
        if role is None and measure is not None:
            role = "measure"
        if role in _STRUCTURAL:
            for e in self.columns:
                if e.role == role and e is not entry:
                    e.role, e.confidence = "ignore", "user"
        if role is not None:
            entry.role = role
        if role is not None and role != "measure":
            entry.measure = None
        if measure is not None:
            entry.measure = measure
        if scale is not None:
            entry.scale = float(scale)
        if entry.role == "measure" and not entry.measure:
            raise ValueError(f"{source!r} is marked as a measure but no measure name was given")
        entry.confidence = "user"
        return self

    def column(self, role: Role) -> str | None:
        """The source column holding a structural role, or None."""
        return next((e.source for e in self.columns if e.role == role), None)

    def measures(self) -> list[ColumnEntry]:
        """Entries that will be imported as measures."""
        pool = self.labels if self.layout == "long" else self.columns
        return [e for e in pool if e.role == "measure"]

    def to_preset(self, id: str, name: str | None = None, *, verified: bool = False, notes: str = "") -> BrandPreset:
        """This mapping as a reusable preset.

        Set ``verified=True`` only when the mapping was checked against a real
        export of that device; that is what the flag tells the next user.
        """
        time = self.column("time")
        subject = self.column("subject")
        return BrandPreset(id=id, name=name or id, layout=self.layout, verified=verified,
                           columns={e.source: Target(e.measure, e.scale) for e in self.measures()},
                           time_aliases=(time,) + TIME_ALIASES if time else TIME_ALIASES,
                           subject_aliases=(subject,) + SUBJECT_ALIASES if subject else SUBJECT_ALIASES,
                           notes=notes)

    def _find(self, source: str) -> ColumnEntry:
        for e in [*self.columns, *self.labels]:
            if e.source == source:
                return e
        have = [e.source for e in [*self.columns, *self.labels]]
        raise KeyError(f"{source!r} is not in this mapping; entries: {have}")


def propose_mapping(source: str | Path | pd.DataFrame, preset: str | BrandPreset = "generic_wide", *,
                    preset_directory: str | Path | None = None) -> ColumnMapping:
    """Guess what every column of an export is.

    Passes, most trustworthy first: the preset's own column names and its
    time/subject aliases; the generic structural names (``timestamp``,
    ``subject``...); then, for measures, the canonical name exactly, a known
    vendor alias, or a loose match with units and punctuation stripped (so
    ``HRV (ms)`` reaches ``HRV_RMSSD``). Nothing further is guessed.

    Parameters
    ----------
    source
        A CSV file, a DataFrame, or (for the ``e4`` layout) the folder of
        per-signal files.
    preset
        Preset id or object; its ``layout`` decides how the file is read.
    """
    p = get_preset(preset, preset_directory)
    if p.layout == "e4":
        stems = sorted(f.stem for f in Path(source).glob("*.csv"))
        cols = [_e4_entry(s, p) for s in stems]
        return ColumnMapping("e4", cols, [], p.id)

    df = source if isinstance(source, pd.DataFrame) else pd.read_csv(source, nrows=None if p.layout == "long" else 5,
                                                                            skiprows=p.skip_rows)
    cols = [_column_entry(str(c), p) for c in df.columns]
    _keep_best(cols, "time", [*p.time_aliases, *TIME_ALIASES])
    _keep_best(cols, "subject", [*p.subject_aliases, *SUBJECT_ALIASES])
    labels: list[ColumnEntry] = []
    if p.layout == "long":
        label_col = next((e.source for e in cols if e.role == "label"), None)
        if label_col is not None:
            labels = [_label_entry(str(v), p) for v in pd.unique(df[label_col].dropna().astype(str))]
    return ColumnMapping(p.layout, cols, labels, p.id)


def _column_entry(col: str, p: BrandPreset) -> ColumnEntry:
    if col.strip().lower() in {c.lower() for c in p.ignore}:
        return ColumnEntry(col)
    low = col.strip().lower()
    t = p.target(col)
    if t is not None and p.layout != "long":
        return ColumnEntry(col, "measure", t.measure, t.scale, "preset")
    if low in (a.lower() for a in p.time_aliases):
        return ColumnEntry(col, "time", confidence="preset")
    if low in (a.lower() for a in p.subject_aliases):
        return ColumnEntry(col, "subject", confidence="preset")
    for role, aliases in (("time", TIME_ALIASES), ("subject", SUBJECT_ALIASES), ("session", SESSION_ALIASES)):
        if low in aliases:
            return ColumnEntry(col, role, confidence="exact")
    if p.layout == "long":
        for role, aliases in (("label", LABEL_ALIASES), ("value", VALUE_ALIASES)):
            if low in aliases:
                return ColumnEntry(col, role, confidence="exact")
        return ColumnEntry(col)
    name, how = match_measure(col)
    return ColumnEntry(col, "measure", name, 1.0, how) if name else ColumnEntry(col)


def _label_entry(label: str, p: BrandPreset) -> ColumnEntry:
    t = p.target(label)
    if t is not None:
        return ColumnEntry(label, "measure", t.measure, t.scale, "preset")
    name, how = match_measure(label)
    return ColumnEntry(label, "measure", name, 1.0, how) if name else ColumnEntry(label)


def _e4_entry(stem: str, p: BrandPreset) -> ColumnEntry:
    t = p.target(stem)
    return ColumnEntry(stem, "measure", t.measure, t.scale, "preset") if t else ColumnEntry(stem)


def _keep_best(cols: list[ColumnEntry], role: str, priority: Iterable[str]) -> None:
    """Leave one column in ``role``: the earliest in ``priority`` order."""
    hits = [e for e in cols if e.role == role]
    if len(hits) < 2:
        return
    order = {a.lower(): i for i, a in reversed(list(enumerate(priority)))}
    best = min(hits, key=lambda e: order.get(e.source.lower(), len(order)))
    for e in hits:
        if e is not best:
            e.role, e.confidence = "ignore", "none"

