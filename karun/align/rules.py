"""How a stream is reduced to one value per session: the rule catalogue.

A wearable produces thousands of readings; a session is one event. Which
readings belong to it is a decision per *measure*, not per study, and getting
it wrong fails silently:

* one pre-session window for everything empties sleep: a two-hour window
  before a 10:00 session contains no part of last night, so the covariate is
  NaN for every session and drops out of the model unnoticed;
* one whole-day mean for everything dilutes HRV: an evening eight hours after
  the session weighs as much as the ten minutes before it;
* averaging step counts reports a typical minute (12) instead of the day's
  activity (4,000).

Each :class:`Rule` names a window relative to the session and a statistic.
Window bounds are half-open, ``[lo, hi)``, so a reading on a boundary belongs to
exactly one of two adjacent windows. All times are naive local wall-clock
times (see :mod:`karun.align.align`).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import pandas as pd

Anchor = Literal["start", "end", "session", "day", "previous_day", "night", "days_before"]
Statistic = Literal["aggregate", "mean", "median", "sum", "nearest", "last"]


@dataclass(frozen=True)
class Rule:
    """A window relative to a session, and how readings inside it become one number.

    Parameters
    ----------
    id, name, description
    anchor
        ``start``/``end``: hours ``window`` relative to session start or end.
        ``session``: from start to end. ``day``: the calendar day of the
        session start. ``previous_day``: the calendar day before.
        ``night``: from ``evening_hour`` on the previous day to session start.
        ``days_before``: the ``days`` whole calendar days before the session
        day, each reduced to a daily value first.
    window
        ``(from_h, to_h)`` for the ``start``/``end`` anchors. For ``nearest``
        and ``last`` it bounds how far a reading may be from session start.
    statistic
        ``aggregate`` uses the measure's own aggregation (sum for counts,
        mean otherwise); ``nearest`` takes the single reading closest to
        session start; ``last`` the most recent reading at or before it.
    evening_hour
        Start of the ``night`` window. 20:00 keeps people who go to bed after
        midnight inside it, which a previous-calendar-day rule would exclude
        precisely for the late nights that matter most.
    days
        Number of days for ``days_before``.
    """
    id: str
    name: str
    anchor: Anchor
    statistic: Statistic
    window: tuple[float, float] | None = None
    evening_hour: float = 20.0
    days: int = 7
    description: str = ""

    @property
    def hour_scale(self) -> bool:
        """True when the rule needs session times accurate to the hour, not the day."""
        return self.anchor in ("start", "end", "session") or self.statistic == "nearest"

    def with_(self, **changes) -> "Rule":
        """A copy with some parameters changed, e.g. ``rule("presession").with_(window=(-1, 0))``."""
        return replace(self, **changes)


_R = Rule
RULES: dict[str, Rule] = {r.id: r for r in (
    _R("presession", "Pre-session window", "start", "aggregate", (-2.0, 0.0),
       description="The two hours before the session starts: the state the person brought to the task. "
                   "For a wristband not worn during recording; the fallback default when sessions have no end."),
    _R("during", "During the session", "session", "aggregate",
       description="From session start to end: the state during the recording itself. The default for "
                   "heart rate, HRV, EDA and other continuous sensor channels, for a wristband worn during "
                   "the session."),
    _R("postsession", "Post-session window", "end", "aggregate", (0.0, 2.0),
       description="The two hours after the session ends, for measures the task is expected to move."),
    _R("same_day_mean", "Same day, mean", "day", "mean",
       description="Mean over the session's calendar day. For mood-like EMA items, where a day's mean is "
                   "steadier than one prompt and missed prompts degrade it gracefully."),
    _R("daily_sum", "Same day, total", "day", "sum",
       description="Total over the session's calendar day. The reduction for step and calorie counts."),
    _R("previous_day", "Previous calendar day", "previous_day", "aggregate",
       description="The whole day before. For vendor daily scores (resting HR, recovery) that describe the "
                   "preceding 24 hours."),
    _R("previous_night", "Previous night", "night", "aggregate",
       description="From 20:00 the evening before to session start. The rule for sleep: the night a session "
                   "follows has ended when it begins, so every forward-looking window misses it."),
    _R("nearest", "Nearest reading", "start", "nearest", (-3.0, 3.0),
       description="The single reading closest to session start within the tolerance window. For momentary "
                   "EMA items (stress, focus) whose value at the session is the point."),
    _R("last", "Most recent reading", "start", "last", (-24.0, 0.0),
       description="The last reading at or before session start, within a day. For values carried forward "
                   "until they change, such as a medication flag."),
    _R("rolling_mean", "Rolling N-day mean", "days_before", "aggregate", days=7,
       description="Mean of the daily values over the N whole days before the session day (each day summed "
                   "for counts, averaged otherwise). A habitual level: usual sleep, usual activity."),
)}


def rule(rule_id: str | Rule, **changes) -> Rule:
    """A catalogue rule by id, optionally with parameters changed."""
    if isinstance(rule_id, Rule):
        return rule_id.with_(**changes) if changes else rule_id
    try:
        r = RULES[rule_id]
    except KeyError:
        raise KeyError(f"unknown alignment rule {rule_id!r}; known: {sorted(RULES)}") from None
    return r.with_(**changes) if changes else r


def rule_table() -> pd.DataFrame:
    """The catalogue, one row per rule."""
    return pd.DataFrame([{"rule": r.id, "name": r.name, "anchor": r.anchor, "statistic": r.statistic,
                          "window_h": r.window, "description": r.description} for r in RULES.values()])
