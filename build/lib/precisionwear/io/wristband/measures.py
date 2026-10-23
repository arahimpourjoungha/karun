"""The canonical wristband measures every device export is mapped onto.

Vendors call the same quantity ``bpm``, ``heart_rate``, ``HR`` or
``heartRateValue``. Mapping each export onto one name means an analysis written
against ``HeartRate`` survives a change of device, and it lets each measure
carry the facts that decide how it may be reduced to one value per session:

kind
    ``rate``   a physiological rate sampled through the day (heart rate,
               respiration); a window mean is meaningful.
    ``state``  a level sampled through the day (HRV, EDA, skin temperature).
    ``count``  increments accumulated over an interval (steps, calories). These
               are summed, never averaged: the mean of per-minute step counts is
               a typical minute, not the day's activity, and the two differ by
               three orders of magnitude while both look plausible.
    ``daily``  already one value per day or night (resting HR, sleep). A short
               pre-session window misses it entirely, because the night it
               describes ended hours before the session.
aggregation
    ``sum`` or ``mean``: how readings inside a window combine. Sleep minutes are
    summed (a night split into two logged bouts is one night's sleep); sleep
    efficiency is averaged.
default_rule
    The :mod:`precisionwear.align` rule used unless a study overrides it.

Anything not listed still imports under its own name and is aligned as a
state measure; the catalogue gets the common cases right by default and does
not restrict what can be recorded.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

import pandas as pd

Kind = Literal["rate", "state", "count", "daily"]
Aggregation = Literal["mean", "sum"]


@dataclass(frozen=True)
class Measure:
    """One canonical wristband measure."""
    name: str
    unit: str
    kind: Kind
    default_rule: str
    aggregation: Aggregation
    description: str
    aliases: tuple[str, ...] = field(default=())


_M = Measure
MEASURES: dict[str, Measure] = {m.name: m for m in (
    _M("HeartRate", "bpm", "rate", "presession", "mean", "Heart rate, instantaneous or per-interval average.",
       ("hr", "bpm", "heart_rate", "heartrate", "heartratevalue", "pulse")),
    _M("RestingHR", "bpm", "daily", "previous_day", "mean",
       "Resting heart rate, one value per day computed from overnight data.",
       ("resting_heart_rate", "restingheartrate", "rhr", "lowest_heart_rate")),
    _M("HRV_RMSSD", "ms", "state", "presession", "mean",
       "Root mean square of successive inter-beat differences; the usual parasympathetic index.",
       ("hrv", "rmssd", "hrv_rmssd", "hrv_rmssd_milli", "average_hrv")),
    _M("HRV_SDNN", "ms", "state", "presession", "mean", "Standard deviation of normal-to-normal intervals.",
       ("sdnn", "hrv_sdnn")),
    _M("IBI", "ms", "state", "presession", "mean",
       "Inter-beat interval. Kept as a stream so HRV can be computed over a chosen window.",
       ("ibi", "rr", "rr_interval", "nn")),
    _M("EDA", "uS", "state", "presession", "mean", "Electrodermal activity (skin conductance); sympathetic arousal.",
       ("eda", "gsr", "skin_conductance", "eda_us")),
    _M("SpO2", "%", "state", "presession", "mean", "Peripheral oxygen saturation.",
       ("spo2", "oxygen_saturation", "sp02")),
    _M("RespRate", "breaths/min", "rate", "presession", "mean", "Respiration rate.",
       ("respiratory_rate", "resp_rate", "breathing_rate", "respiration")),
    _M("SkinTemp", "degC", "state", "presession", "mean", "Peripheral skin temperature.",
       ("temp", "temperature", "skin_temperature", "skin_temp", "temp_c")),
    _M("BVP", "a.u.", "state", "during", "mean", "Blood volume pulse (photoplethysmogram).", ("bvp", "ppg")),
    _M("ActivityLevel", "g", "state", "presession", "mean",
       "Accelerometer magnitude or a vendor activity index.", ("acc", "activity", "movement", "enmo")),
    _M("Steps", "count", "count", "daily_sum", "sum", "Step count increments.", ("steps", "step_count")),
    _M("Calories", "kcal", "count", "daily_sum", "sum", "Energy expenditure increments.",
       ("calories", "kcal", "energy", "active_calories")),
    _M("ActiveMinutes", "min", "count", "daily_sum", "sum", "Minutes of moderate-to-vigorous activity.",
       ("active_minutes", "very_active_minutes", "intensity_minutes")),
    _M("SleepMinutes", "min", "daily", "previous_night", "sum",
       "Minutes asleep. Bouts logged separately within one night are summed.",
       ("minutesasleep", "minutes_asleep", "sleep", "total_sleep", "sleep_minutes")),
    _M("SleepEfficiency", "%", "daily", "previous_night", "mean", "Time asleep over time in bed.",
       ("efficiency", "sleep_efficiency", "sleep_efficiency_percentage")),
    _M("DeepSleepMinutes", "min", "daily", "previous_night", "sum", "Deep (slow-wave) sleep.",
       ("deep", "deep_sleep", "deep_sleep_minutes")),
    _M("REMSleepMinutes", "min", "daily", "previous_night", "sum", "REM sleep.",
       ("rem", "rem_sleep", "rem_sleep_minutes")),
    _M("Recovery", "%", "daily", "previous_day", "mean", "Vendor readiness or recovery score.",
       ("recovery", "recovery_score", "readiness", "readiness_score")),
    _M("Strain", "a.u.", "daily", "previous_day", "mean", "Vendor cumulative exertion score.",
       ("strain", "day_strain")),
)}


def get_measure(name: str) -> Measure | None:
    """The catalogue entry for ``name``, or None if it is not a canonical measure."""
    return MEASURES.get(name)


def measure_table() -> pd.DataFrame:
    """The catalogue as a table, one row per measure."""
    return pd.DataFrame([{"measure": m.name, "unit": m.unit, "kind": m.kind, "aggregation": m.aggregation,
                          "default_rule": m.default_rule, "description": m.description} for m in MEASURES.values()])


def loosen(text: str) -> str:
    """``'HRV (ms)'`` -> ``'hrv'``: case, punctuation and a trailing unit removed."""
    s = re.sub(r"\(.*?\)|\[.*?\]", "", str(text).lower())
    s = re.sub(r"[^a-z0-9]", "", s)
    return re.sub(r"(ms|bpm|secs?|seconds|mins?|minutes|hrs?|hours|percent|pct|us|degc|c)$", "", s) or s


def match_measure(column: str) -> tuple[str | None, str]:
    """Canonical measure for a column header, with how it was matched.

    Returns ``(name, confidence)``: ``'exact'`` when the header is the canonical
    name, ``'alias'`` for a known vendor spelling, ``'loose'`` when it matches
    only once units and punctuation are stripped, ``(None, 'none')`` otherwise.
    Nothing further is guessed: inventing a measure from an unrecognised
    column is worse than leaving it for the user to map.
    """
    low = str(column).strip().lower()
    for m in MEASURES.values():
        if low == m.name.lower():
            return m.name, "exact"
    for m in MEASURES.values():
        if low in m.aliases:
            return m.name, "alias"
    key = loosen(column)
    for m in MEASURES.values():
        if key in {loosen(m.name), *(loosen(a) for a in m.aliases)}:
            return m.name, "loose"
    return None, "none"
