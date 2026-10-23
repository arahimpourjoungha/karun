"""The shape of a study's data: who was measured, how often, in what order, in which arm.

A design check is only as good as its counting, so the counting lives in one
place. Sessions are gathered from every table that can hold them (the sessions
table, features, maps): a study assembled from features alone still has a
shape.

Time order is the part that is easy to get silently wrong. ``Study`` ranks
sessions by start time, and when no start time is known every session of a
person gets the same rank. Such ties are treated as *no* order, and numeric
session labels are used instead when they exist; otherwise the subject is
marked unordered, and analyses whose answer depends on order refuse them
rather than guessing.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..core import Study

SESSION_VIEW = ["subject", "session", "order", "phase", "start"]


def session_table(study: Study) -> pd.DataFrame:
    """One row per subject x session: subject, session, order, phase, start, arm.

    ``order`` is the sessions table's order when it is finite and distinct
    within the subject, else the numeric session label, else NaN. ``arm`` is
    the participant's ``group`` ('' when unassigned).
    """
    parts = [study.sessions[["subject", "session"]]] if len(study.sessions) else []
    if len(study.features):
        parts.append(study.features[["subject", "session"]])
    for maps in study.maps.values():
        parts.append(pd.DataFrame({"subject": [str(m.subject) for m in maps],
                                   "session": [str(m.session) for m in maps]}))
    if not parts:
        return pd.DataFrame(columns=SESSION_VIEW + ["arm"])
    keys = pd.concat(parts, ignore_index=True).astype(str).drop_duplicates(ignore_index=True)
    if len(study.sessions):
        s = study.sessions.drop_duplicates(["subject", "session"])[SESSION_VIEW]
        keys = keys.merge(s, on=["subject", "session"], how="left")
    else:
        keys = keys.assign(order=np.nan, phase=np.nan, start=pd.NaT)
    keys["order"] = _resolve_order(keys)
    arms = arms_of(study).to_dict()
    keys["arm"] = [arms.get(sb, "") for sb in keys["subject"]]
    return keys.sort_values(["subject", "order", "session"], kind="stable", ignore_index=True)


def arms_of(study: Study) -> pd.Series:
    """Subject -> arm label from ``participants['group']`` (empty when there is none)."""
    p = study.participants
    if not len(p) or "group" not in p:
        return pd.Series(dtype=object)
    p = p.dropna(subset=["group"]).drop_duplicates("subject")
    p = p[p["group"].astype(str).str.strip() != ""]
    return pd.Series(p["group"].astype(str).to_numpy(), index=p["subject"].astype(str).to_numpy())


def _resolve_order(s: pd.DataFrame) -> pd.Series:
    order = pd.to_numeric(s["order"], errors="coerce")
    numeric = pd.to_numeric(s["session"], errors="coerce")
    out = pd.Series(np.nan, index=s.index)
    for _, idx in s.groupby("subject").groups.items():
        o, n = order.loc[idx], numeric.loc[idx]
        if o.notna().all() and o.is_unique:
            out.loc[idx] = o
        elif n.notna().all() and n.is_unique:
            out.loc[idx] = n
    return out


@dataclass(frozen=True)
class DataShape:
    """Counts the design gate works from.

    Attributes
    ----------
    sessions : Series
        Distinct sessions per subject.
    arms : Series
        Subject -> arm label, '' when unassigned.
    ordered : Series
        Subject -> whether every one of their sessions has a distinct time order.
    phases : Series
        Subject -> number of distinct non-missing phases among their sessions.
    """
    sessions: pd.Series
    arms: pd.Series
    ordered: pd.Series
    phases: pd.Series

    @property
    def n_subjects(self) -> int:
        return int(self.sessions.size)

    def arm_sizes(self, min_sessions: int = 1) -> pd.Series:
        """Subjects with at least ``min_sessions`` sessions, counted per assigned arm."""
        ok = self.sessions.index[self.sessions >= min_sessions]
        a = self.arms.reindex(ok).fillna("")
        return a[a != ""].value_counts().sort_index()

    @classmethod
    def from_table(cls, table: pd.DataFrame) -> "DataShape":
        """Shape of a long table with subject and session (and optionally order, phase, arm) columns.

        Rows with any non-finite ``value`` should be removed by the caller
        first: the shape must describe the data an analysis will actually use.
        """
        t = table.drop_duplicates(["subject", "session"])
        g = t.groupby("subject", sort=True)
        sessions = g["session"].nunique()
        if "order" in t:
            ordered = g["order"].agg(lambda o: bool(o.notna().all() and o.is_unique))
        else:
            ordered = pd.Series(False, index=sessions.index)
        phases = g["phase"].agg(lambda p: p.dropna().astype(str).nunique()) if "phase" in t \
            else pd.Series(0, index=sessions.index)
        arms = (g["arm"].first().astype(object).where(lambda a: a.notna(), "") if "arm" in t
                else pd.Series("", index=sessions.index, dtype=object))
        return cls(sessions=sessions, arms=arms, ordered=ordered, phases=phases)


def shape_of(study: Study) -> DataShape:
    """The shape of everything the study holds."""
    return DataShape.from_table(session_table(study))
