"""Timestamp parsing and small helpers shared by the wristband and EMA readers.

Time-zone policy
----------------
Every timestamp leaving a reader is a *naive local wall-clock time*: the time
the participant's own clock showed. Sessions are scheduled and logged that way,
sleep is "the night before" on that clock, and an EMA prompt at 08:00 means
08:00 where the person was. So:

* text timestamps without an offset are taken as local and left alone;
* text timestamps with an offset (``+02:00``, ``Z``) are converted to ``tz``
  when it is given, and otherwise keep the wall-clock time as written (the
  offset is dropped, with a :class:`TimeZoneWarning` when it was UTC, since a
  UTC wall clock is rarely the participant's);
* epoch numbers (seconds or milliseconds) are UTC by definition and are
  converted to ``tz``; without ``tz`` they stay in UTC and a
  :class:`TimeZoneWarning` says so.

Mixing devices that log in different conventions is therefore safe only when
``tz`` is passed for the epoch-based ones. Daylight-saving transitions are not
modelled: a wall clock that jumps an hour makes one night an hour shorter or
longer, which is what the participant lived.
"""
from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from ..core import STREAM_COLUMNS
from ..errors import PrecisionwearWarning


class ReaderWarning(PrecisionwearWarning):
    """A reader dropped, recoded or guessed at something in an input file."""


class TimeZoneWarning(ReaderWarning):
    """Timestamps carried, or lacked, zone information that had to be assumed."""


class AmbiguousDateWarning(ReaderWarning):
    """Day-first and month-first readings of a date column both parse."""


_ISO = re.compile(r"^\s*\d{4}-\d{1,2}-\d{1,2}")
_SLASH = re.compile(r"^\s*(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{2,4})\b")
_OFFSET = re.compile(r"(?:Z|[+-]\d{2}:?\d{2})\s*$")
_CLOCK = re.compile(r"^\s*(\d{1,2}):(\d{2})(?::(\d{2}))?\s*([AaPp][Mm])?\s*$")


def parse_timestamps(values: pd.Series | np.ndarray | list, *, tz: str | None = None,
                     dayfirst: bool | None = None, label: str = "timestamps") -> pd.Series:
    """Parse a column of timestamps to naive local wall-clock time.

    Parameters
    ----------
    values
        Text, epoch numbers or datetimes.
    tz : str, optional
        IANA zone of the participant (``"Europe/London"``). Needed for epoch
        numbers and offset-aware text to land on the local clock.
    dayfirst : bool, optional
        Force the reading of slash and dot dates. By default it is inferred
        from the whole column: one value with a first field above 12 settles
        day-first for every row, one with a second field above 12 settles
        month-first; when nothing settles it, dotted dates are read day-first
        and slashed ones month-first, with an :class:`AmbiguousDateWarning`.
        Inferring per column rather than per row is what keeps ``7/5/26`` from
        meaning 5 July on one row and 7 May on the next.
    label : str
        Name used in warnings.

    Returns
    -------
    pandas.Series
        ``datetime64`` without zone; NaT where a value could not be parsed.
    """
    s = pd.Series(values).reset_index(drop=True)
    if isinstance(s.dtype, pd.DatetimeTZDtype):
        return _to_local(s, tz)
    if pd.api.types.is_datetime64_any_dtype(s):
        return s.astype("datetime64[ns]")
    numeric = pd.to_numeric(s, errors="coerce")
    present = s.notna() & (s.astype(str).str.strip() != "")
    if present.any() and numeric[present].notna().all():
        return _from_epoch(numeric, tz, label)

    text = s.astype("string").str.strip()
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    iso = text.str.match(_ISO).fillna(False).astype(bool)
    slash = text.str.match(_SLASH).fillna(False).astype(bool)
    other = present & ~iso & ~slash
    if iso.any():
        out[iso] = _parse_text(text[iso], tz, label, dayfirst=False)
    if slash.any():
        first = _slash_dayfirst(text[slash], dayfirst, label)
        out[slash] = _parse_text(text[slash], tz, label, dayfirst=first)
    if other.any():
        out[other] = _parse_text(text[other], tz, label, dayfirst=bool(dayfirst))
    return out


def parse_clock(values: pd.Series) -> pd.Series:
    """Clock times (``"9:05"``, ``"21:30:00"``, ``"9:05 PM"``) as timedeltas since midnight."""
    m = pd.Series(values).astype("string").str.extract(_CLOCK)
    h = pd.to_numeric(m[0], errors="coerce")
    pm = m[3].str.lower().fillna("")
    h = h.where(~((pm == "pm") & (h < 12)), h + 12).where(~((pm == "am") & (h == 12)), 0)
    sec = h * 3600 + pd.to_numeric(m[1], errors="coerce") * 60 + pd.to_numeric(m[2], errors="coerce").fillna(0)
    return pd.to_timedelta(sec, unit="s")


def _to_local(s: pd.Series, tz: str | None) -> pd.Series:
    if tz is not None:
        s = s.dt.tz_convert(tz)
    return s.dt.tz_localize(None).astype("datetime64[ns]")


def _from_epoch(x: pd.Series, tz: str | None, label: str) -> pd.Series:
    # No plausible study date is ambiguous between seconds and milliseconds.
    unit = "ms" if np.nanmedian(np.abs(x.to_numpy(float))) > 1e11 else "s"
    t = pd.to_datetime(x, unit=unit, utc=True, errors="coerce")
    if tz is None:
        warnings.warn(f"{label}: epoch times are UTC and no tz was given, so they stay in UTC. "
                      "Pass tz='<participant zone>' or sessions logged on the local clock will be "
                      "misaligned by the UTC offset.", TimeZoneWarning, stacklevel=3)
    return _to_local(t, tz)


_TIME_PARTS = ("", " %H:%M", " %H:%M:%S", " %I:%M %p", " %I:%M:%S %p", "T%H:%M", "T%H:%M:%S", " %H:%M:%S.%f",
               "T%H:%M:%S.%f")


def _fast_parse(text: pd.Series, dayfirst: bool) -> pd.Series:
    """Parse with the one explicit format that reads a sample of the column, else value by value.

    Exports are written by one program with one format, and an explicit
    format is two orders of magnitude faster than guessing per value on a
    minute-level year of data.
    """
    sample = text.dropna().iloc[:50]
    first = sample.iloc[0] if len(sample) else ""
    if _ISO.match(first):
        dates = ["%Y-%m-%d"]
    else:
        sep = next((c for c in "/.-" if c in first[:6]), "/")
        dm = ("%d", "%m") if dayfirst else ("%m", "%d")
        dates = [sep.join((*dm, y)) for y in ("%Y", "%y")]
    for fmt in (d + t for d in dates for t in _TIME_PARTS):
        if pd.to_datetime(sample, format=fmt, errors="coerce").notna().all():
            parsed = pd.to_datetime(text, format=fmt, errors="coerce")
            if parsed.notna().sum() == text.notna().sum():
                return parsed.astype("datetime64[ns]")
    return pd.to_datetime(text, format="mixed", dayfirst=dayfirst, errors="coerce").astype("datetime64[ns]")


def _parse_text(text: pd.Series, tz: str | None, label: str, *, dayfirst: bool) -> pd.Series:
    has_offset = text.str.contains(_OFFSET, regex=True).fillna(False).astype(bool)
    out = pd.Series(pd.NaT, index=text.index, dtype="datetime64[ns]")
    plain = text[~has_offset]
    if len(plain):
        out[~has_offset] = _fast_parse(plain, dayfirst)
    if has_offset.any():
        aware = text[has_offset]
        if tz is not None:
            parsed = pd.to_datetime(aware, format="mixed", dayfirst=dayfirst, utc=True, errors="coerce")
            out[has_offset] = _to_local(parsed, tz)
        else:
            if aware.str.contains(r"(?:Z|[+-]00:?00)\s*$", regex=True).any():
                warnings.warn(f"{label}: timestamps are written in UTC and no tz was given; the UTC "
                              "wall clock is kept, which is not the participant's local time.",
                              TimeZoneWarning, stacklevel=4)
            out[has_offset] = _fast_parse(aware.str.replace(_OFFSET, "", regex=True), dayfirst)
    return out


def _slash_dayfirst(text: pd.Series, dayfirst: bool | None, label: str) -> bool:
    if dayfirst is not None:
        return dayfirst
    parts = text.str.extract(_SLASH).astype(float)
    day_first = bool((parts[0] > 12).any())
    month_first = bool((parts[1] > 12).any())
    if day_first and month_first:
        raise ValueError(f"{label}: some slash dates are day-first ({text[parts[0] > 12].iloc[0]!r}) and "
                         f"some month-first ({text[parts[1] > 12].iloc[0]!r}) in the same column. Split "
                         "the file by source or pass dayfirst= explicitly.")
    if not day_first and not month_first:
        # Dotted dates (31.12.2026) are a day-first convention; slashes default to month-first.
        dotted = bool(text.str.match(r"^\s*\d{1,2}\.\d{1,2}\.").all())
        warnings.warn(f"{label}: dates like {text.iloc[0]!r} read the same either way round (no field "
                      f"above 12); reading them {'day' if dotted else 'month'}-first. If that is wrong every "
                      f"reading lands in the wrong month; pass dayfirst={not dotted}.", AmbiguousDateWarning,
                      stacklevel=4)
        return dotted
    return day_first


#: A subject id in a path: three to nine digits not glued to a letter. Ten or more
#: digits is a Unix time and a run after a letter is a device serial, as in the
#: E4 folder name ``1767625200_A01234``; neither is a person.
SUBJECT_PATTERN = r"(?<![0-9A-Za-z])\d{3,9}(?!\d)"
# A folder names a subject only when the WHOLE name is an id ("1001",
# "sub-1001", "P1001"): a number inside a longer name ("pytest-102",
# "study_2026", an E4 "<epoch>_<serial>" folder) is not.
SUBJECT_FOLDER_PATTERN = r"(?i)(?:sub(?:ject)?|p(?:articipant)?|s)?[-_]?(\d{3,9})"


def subject_from_path(path: Path, pattern: str = SUBJECT_PATTERN, root: Path | None = None) -> str | None:
    """A subject id from the folders around a file, or from its name, by ``pattern``.

    Folders are tried first, innermost outward, because a wearable export's
    file name usually names the measure rather than the person. A folder
    counts only if its whole name is an id (``1001``, ``sub-1001``,
    ``P1001``); the file name is then searched for ``pattern`` anywhere. The folders
    searched run from the file up to the parent of ``root`` (the folder a
    reader was pointed at), so both ``study/<subject>/...`` and
    ``<subject>/wristband/`` work as a root; without ``root``, the two
    folders above the file. Nothing higher up is searched, so a year or a
    temp directory further up the path is never mistaken for a subject.
    """
    rx = re.compile(pattern)
    folder_rx = re.compile(SUBJECT_FOLDER_PATTERN if pattern == SUBJECT_PATTERN else pattern)
    if root is not None and path.parent.is_relative_to(root.parent.parent):
        folders = path.parent.relative_to(root.parent.parent).parts
    else:
        folders = path.parent.parts[-2:]
    for part in reversed(folders):
        m = folder_rx.fullmatch(part)
        if m:
            return m.group(m.lastindex or 0)
    m = rx.search(path.stem)
    return m.group(0) if m else None


def empty_streams() -> pd.DataFrame:
    return pd.DataFrame({"subject": pd.Series(dtype=str), "timestamp": pd.Series(dtype="datetime64[ns]"),
                         "modality": pd.Series(dtype=str), "measure": pd.Series(dtype=str),
                         "value": pd.Series(dtype=float)})[STREAM_COLUMNS]


def finish_streams(frames: list[pd.DataFrame], label: str) -> pd.DataFrame:
    """Stack reader output, drop readings that cannot be placed or have no value."""
    if not frames:
        return empty_streams()
    out = pd.concat(frames, ignore_index=True)
    bad = out["timestamp"].isna() | ~np.isfinite(out["value"].to_numpy(float))
    if bad.any():
        n_time = int(out["timestamp"].isna().sum())
        if n_time:
            warnings.warn(f"{label}: {n_time} of {len(out)} readings had no usable timestamp and were "
                          "dropped; a reading that cannot be placed in time cannot be aligned.",
                          ReaderWarning, stacklevel=3)
        out = out[~bad]
    out["subject"] = out["subject"].astype(str)
    return out.sort_values(["subject", "measure", "timestamp"], kind="stable").reset_index(drop=True)[STREAM_COLUMNS]
