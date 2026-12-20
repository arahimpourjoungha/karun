"""Device presets: a starting guess at how a vendor's export maps onto canonical measures.

A preset says how the file is shaped (``layout``), which columns may hold the
timestamp and the subject, and which vendor column or label is which canonical
measure, with a unit conversion. It is only ever a starting point:
:func:`~karun.io.wristband.propose_mapping` turns it into an editable
:class:`~karun.io.wristband.ColumnMapping`, and a corrected mapping can
be saved back as a preset of the user's own with :func:`save_preset`.

``verified`` says whether to trust a preset. ``True`` means the column names were
checked against a real export from that device; ``False`` means they are a
reasonable reading of the vendor's documented format written without a sample
file. Of the built-in presets only ``webe`` is verified. An unverified preset that
guesses wrong costs one pass over the mapping; refusing to offer the device at
all would cost the import.

Layouts:

``long``  one row per reading: timestamp, measure label, value.
``wide``  one row per timestamp (or day), one column per measure.
``e4``    a folder of headerless per-signal CSVs; row 1 is the start time as a
          Unix epoch, row 2 the sample rate in Hz, then the samples. ``IBI.csv``
          instead holds (seconds since start, interval in seconds) pairs.

Saved presets live in a user directory, never inside the installed package:
``$KARUN_PRESET_DIR`` if set, otherwise ``~/.karun/presets``.
A saved preset wins over a built-in of the same id.
"""
from __future__ import annotations

import json
import os
import re
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import pandas as pd

from .._common import ReaderWarning
from .measures import MEASURES

Layout = Literal["long", "wide", "e4"]

TIME_ALIASES = ("timestamp", "time", "datetime", "date_time", "date", "recorded_at", "day", "start_time")
SUBJECT_ALIASES = ("subject", "subject_id", "participant", "participant_id", "user_id")
SESSION_ALIASES = ("session", "session_id", "visit")
LABEL_ALIASES = ("measure", "metric", "type", "signal", "variable", "data_type")
VALUE_ALIASES = ("value", "reading", "val")


@dataclass(frozen=True)
class Target:
    """A canonical measure and the multiplier that converts the vendor unit to it."""
    measure: str
    scale: float = 1.0


@dataclass(frozen=True)
class BrandPreset:
    """How one device's export maps onto canonical measures.

    ``columns`` maps a vendor column header (wide), measure label (long) or
    signal file stem (e4) to its :class:`Target`. Matching is case-insensitive.
    ``device_id`` columns are deliberately never subject aliases: one person
    recorded on two units, or two people sharing one, would be silently split
    or merged.
    """
    id: str
    name: str
    layout: Layout
    verified: bool
    columns: dict[str, Target] = field(default_factory=dict)
    time_aliases: tuple[str, ...] = TIME_ALIASES
    subject_aliases: tuple[str, ...] = SUBJECT_ALIASES
    notes: str = ""
    #: Lines above the header row (a title or report banner) to skip.
    skip_rows: int = 0
    #: Rows with an empty timestamp cell are dropped silently instead of being
    #: reported; for exports that interleave untimed high-rate samples with
    #: timed rows.
    untimed_rows_expected: bool = False
    #: Vendor columns in which 0 means "no reading" rather than a value.
    zero_is_missing: tuple[str, ...] = ()
    #: Vendor columns never mapped, even where a generic alias would match
    #: (running totals, for instance, that are not per-reading values).
    ignore: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        d = asdict(self)
        d["columns"] = {k: asdict(v) for k, v in self.columns.items()}
        d["time_aliases"], d["subject_aliases"] = list(self.time_aliases), list(self.subject_aliases)
        d["zero_is_missing"], d["ignore"] = list(self.zero_is_missing), list(self.ignore)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "BrandPreset":
        missing = {"id", "name", "layout"} - set(d)
        if missing:
            raise ValueError(f"preset is missing {sorted(missing)}")
        if d["layout"] not in ("long", "wide", "e4"):
            raise ValueError(f"preset layout must be long, wide or e4, not {d['layout']!r}")
        cols = {k: Target(**v) if isinstance(v, dict) else Target(str(v)) for k, v in d.get("columns", {}).items()}
        return cls(id=str(d["id"]), name=str(d["name"]), layout=d["layout"], verified=bool(d.get("verified", False)),
                   columns=cols, time_aliases=tuple(d.get("time_aliases", TIME_ALIASES)),
                   subject_aliases=tuple(d.get("subject_aliases", SUBJECT_ALIASES)), notes=str(d.get("notes", "")),
                   skip_rows=int(d.get("skip_rows", 0)),
                   untimed_rows_expected=bool(d.get("untimed_rows_expected", False)),
                   zero_is_missing=tuple(d.get("zero_is_missing", ())), ignore=tuple(d.get("ignore", ())))

    def target(self, key: str) -> Target | None:
        low = str(key).strip().lower()
        return next((t for k, t in self.columns.items() if k.lower() == low), None)


def _t(spec: dict[str, str | tuple[str, float]]) -> dict[str, Target]:
    return {k: Target(*v) if isinstance(v, tuple) else Target(v) for k, v in spec.items()}


_MIN_PER_S, _MIN_PER_MS = 1 / 60, 1 / 60_000

BUILTIN_PRESETS: dict[str, BrandPreset] = {p.id: p for p in (
    BrandPreset("generic_long", "Generic long CSV", "long", False,
                notes="timestamp, measure label and value columns; labels matched against the canonical "
                      "measures and their common vendor spellings."),
    BrandPreset("generic_wide", "Generic wide CSV", "wide", False,
                notes="A timestamp column and one column per measure; headers matched against the canonical "
                      "measures, exactly, by alias, or once units are stripped."),
    BrandPreset("fitbit", "Fitbit-style export", "wide", False, _t({
        "bpm": "HeartRate", "value": "HeartRate", "steps": "Steps", "calories": "Calories",
        "restingHeartRate": "RestingHR", "minutesAsleep": "SleepMinutes", "efficiency": "SleepEfficiency",
        "minutesDeep": "DeepSleepMinutes", "minutesREM": "REMSleepMinutes", "rmssd": "HRV_RMSSD",
        "dailyRmssd": "HRV_RMSSD", "veryActiveMinutes": "ActiveMinutes"}),
        time_aliases=("dateTime", "endTime", "dateOfSleep", "date", "timestamp"),
        notes="One file per measure, each with its own value column. Sleep summaries are stamped by "
              "endTime (wake) where present so they fall inside the previous-night window."),
    BrandPreset("empatica_e4", "Empatica E4-style folder", "e4", False, _t({
        "HR": "HeartRate", "EDA": "EDA", "TEMP": "SkinTemp", "BVP": "BVP", "ACC": ("ActivityLevel", 1 / 64),
        "IBI": ("IBI", 1000.0)}),
        time_aliases=(), subject_aliases=(),
        notes="Point the reader at the folder of one recording. ACC is three columns in 1/64 g and becomes "
              "the vector magnitude in g; IBI arrives in seconds and is stored in ms."),
    BrandPreset("garmin", "Garmin-style export", "wide", False, _t({
        "heartRate": "HeartRate", "restingHeartRate": "RestingHR", "steps": "Steps",
        "totalKilocalories": "Calories", "sleepTimeSeconds": ("SleepMinutes", _MIN_PER_S),
        "deepSleepSeconds": ("DeepSleepMinutes", _MIN_PER_S), "remSleepSeconds": ("REMSleepMinutes", _MIN_PER_S),
        "averageSpO2": "SpO2", "bodyBatteryMostRecentValue": "Recovery", "avgOvernightHrv": "HRV_RMSSD"}),
        time_aliases=("timestamp", "startTimeLocal", "calendarDate"), subject_aliases=("subject", "participant"),
        notes="Durations arrive in seconds and are converted to minutes."),
    BrandPreset("oura", "Oura-style export", "wide", False, _t({
        "average_hrv": "HRV_RMSSD", "lowest_heart_rate": "RestingHR",
        "total_sleep_duration": ("SleepMinutes", _MIN_PER_S), "efficiency": "SleepEfficiency",
        "rem_sleep_duration": ("REMSleepMinutes", _MIN_PER_S), "deep_sleep_duration": ("DeepSleepMinutes", _MIN_PER_S),
        "readiness_score": "Recovery", "steps": "Steps", "active_calories": "Calories"}),
        time_aliases=("bedtime_end", "day", "timestamp"), subject_aliases=("subject", "user_id"),
        notes="Sleep durations arrive in seconds. Rows are stamped by bedtime_end where present."),
    BrandPreset("whoop", "WHOOP-style export", "wide", False, _t({
        "recovery_score": "Recovery", "day_strain": "Strain", "resting_heart_rate": "RestingHR",
        "hrv_rmssd_milli": "HRV_RMSSD", "sleep_efficiency_percentage": "SleepEfficiency",
        "asleep_duration_milli": ("SleepMinutes", _MIN_PER_MS), "spo2_percentage": "SpO2",
        "skin_temp_celsius": "SkinTemp"}),
        time_aliases=("wake_onset", "cycle_end_time", "cycle_start_time", "timestamp"),
        subject_aliases=("subject", "participant"),
        notes="Per-cycle summaries; durations arrive in milliseconds and are converted to minutes."),
    BrandPreset("webe", "WeBe (Healthetile) vital values report", "wide", True, _t({
        "heart_rate_estim": "HeartRate", "temperature": "SkinTemp", "eda": ("EDA", 1000.0),
        "rr_interbeat_interval": "IBI"}),
        time_aliases=("timestamp",), subject_aliases=(), skip_rows=1, untimed_rows_expected=True,
        zero_is_missing=("heart_rate_estim", "temperature", "rr_interbeat_interval"),
        ignore=("kcal", "walk_steps", "run_steps", "cadence", "hr_confidence", "rr_confidence"),
        notes="Checked against a real export. A one-line report banner precedes the header. Vitals are on "
              "the rows stamped with a Unix epoch (about 1 Hz); the untimed rows between them carry the "
              "raw optical samples and are dropped. A zero in heart rate, temperature or the inter-beat "
              "interval means no reading. EDA arrives in mS, in steps of 0.01 mS, and is stored in uS: "
              "at that resolution a session's EDA is mostly the share of readings at the first step above "
              "zero, and a whole session of zeros means no skin contact. kcal and step columns are running "
              "totals and are not imported. Pass the subject explicitly: the banner holds a patient name, "
              "not a study id."),
)}


def preset_dir() -> Path:
    """Where user presets are saved: ``$KARUN_PRESET_DIR`` or ``~/.karun/presets``."""
    env = os.environ.get("KARUN_PRESET_DIR")
    return Path(env).expanduser() if env else Path.home() / ".karun" / "presets"


def save_preset(preset: BrandPreset, directory: str | Path | None = None) -> Path:
    """Write ``preset`` as JSON to the user preset directory (created if needed).

    Unknown target measures are allowed (a study may record something the
    catalogue lacks) but warned about, since a typo there silently becomes a
    new measure.
    """
    unknown = sorted({t.measure for t in preset.columns.values()} - set(MEASURES))
    if unknown:
        warnings.warn(f"preset {preset.id!r} maps onto non-canonical measure(s) {unknown}; they will be "
                      "imported under those names and aligned as state measures.", ReaderWarning, stacklevel=2)
    d = Path(directory) if directory is not None else preset_dir()
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{_safe_id(preset.id)}.json"
    path.write_text(json.dumps(preset.to_dict(), indent=2))
    return path


def load_preset(path: str | Path) -> BrandPreset:
    return BrandPreset.from_dict(json.loads(Path(path).read_text()))


def available_presets(directory: str | Path | None = None) -> dict[str, BrandPreset]:
    """Built-in presets overlaid with the user's saved ones (theirs win on an id clash).

    An unreadable saved file is skipped with a warning rather than taking the
    whole catalogue down with it.
    """
    out = dict(BUILTIN_PRESETS)
    d = Path(directory) if directory is not None else preset_dir()
    for f in sorted(d.glob("*.json")) if d.is_dir() else []:
        try:
            p = load_preset(f)
        except (ValueError, TypeError, KeyError, json.JSONDecodeError) as e:
            warnings.warn(f"ignoring unreadable preset {f.name}: {e}", ReaderWarning, stacklevel=2)
            continue
        out[p.id] = p
    return out


def get_preset(preset: str | BrandPreset, directory: str | Path | None = None) -> BrandPreset:
    if isinstance(preset, BrandPreset):
        return preset
    presets = available_presets(directory)
    key = str(preset).lower()
    for p in presets.values():
        if p.id.lower() == key or p.name.lower() == key:
            return p
    raise KeyError(f"unknown preset {preset!r}; available: {sorted(presets)}")


def preset_table(directory: str | Path | None = None) -> pd.DataFrame:
    """Every available preset with its layout, verification status and notes."""
    return pd.DataFrame([{"id": p.id, "name": p.name, "layout": p.layout, "verified": p.verified,
                          "builtin": p == BUILTIN_PRESETS.get(p.id), "notes": p.notes}
                         for p in available_presets(directory).values()])


def _safe_id(text: str) -> str:
    s = re.sub(r"[^a-z0-9_]+", "_", text.strip().lower()).strip("_")
    if not s:
        raise ValueError(f"preset id {text!r} has no usable characters")
    return s
