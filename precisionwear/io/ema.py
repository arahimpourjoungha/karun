"""Ecological momentary assessment: reading exports, item direction, compliance, composites.

EMA is a different kind of measurement from a wristband, and the difference is
easy to mishandle. A sensor samples on a clock, so a gap means the device was
off. EMA samples when a person answers, so a gap is itself data: prompts go
unanswered at exactly the busy, stressed or unwell moments that matter. The
reader therefore keeps one row per answered item with its own timestamp and
never interpolates, :func:`compliance` makes missed prompts visible per day,
and the default alignment rules for EMA (same-day mean, nearest prompt) degrade
gracefully when prompts are missing.

Item direction
--------------
Items point different ways. For ``mood`` or ``focus`` higher is better; for
``stress`` or ``irritable`` higher is worse; ``sleep_hours`` or ``caffeine`` are
quantities, not ratings; ``activities`` is a coded category. Averaging items of
opposite direction cancels the signal, and averaging a count with a rating is
meaningless, so every item carries a declared :attr:`EMAItem.direction` and
:func:`composite` refuses items whose direction is unknown or that are not
ratings. Declare your own items with :func:`item_catalogue`.
"""
from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable, Literal, Mapping, Sequence

import numpy as np
import pandas as pd

from ..errors import PrecisionwearError
from ._common import SUBJECT_PATTERN, ReaderWarning, finish_streams, parse_clock, parse_timestamps, subject_from_path

MODALITY = "ema"
Direction = Literal["higher_better", "higher_worse", "quantity", "binary", "category", "unknown"]
DIRECTIONS = ("higher_better", "higher_worse", "quantity", "binary", "category", "unknown")
MISSING_CODES = (99, 999, -99, -999)


class UnknownDirectionError(PrecisionwearError, ValueError):
    """An item's direction must be declared before it can be combined with others."""


@dataclass(frozen=True)
class EMAItem:
    """One EMA item.

    ``scale`` is the valid response range ``(low, high)``; it is what reverse
    coding needs and what out-of-range responses are judged against.
    ``default_rule`` is the :mod:`precisionwear.align` rule for the item:
    ``same_day_mean`` for slowly varying, mood-like items where a day's average
    is steadier than any one prompt; ``nearest`` for momentary states (stress,
    focus) whose value at the session is the point.
    """
    name: str
    direction: Direction = "unknown"
    scale: tuple[float, float] | None = None
    default_rule: str = "nearest"
    description: str = ""

    def __post_init__(self) -> None:
        if self.direction not in DIRECTIONS:
            raise ValueError(f"direction must be one of {DIRECTIONS}, not {self.direction!r}")


_I = EMAItem
DEFAULT_ITEMS: dict[str, EMAItem] = {i.name: i for i in (
    _I("mood", "higher_better", None, "same_day_mean", "Overall mood."),
    _I("current_mood", "higher_better", None, "nearest", "Mood at the prompt."),
    _I("energy", "higher_better", None, "same_day_mean", "Energy or alertness."),
    _I("focus", "higher_better", None, "nearest", "Attention or focus at the prompt."),
    _I("motivation", "higher_better", None, "nearest", "Motivation at the prompt."),
    _I("sleep", "higher_better", None, "nearest", "Self-rated quality of the preceding night's sleep."),
    _I("stress", "higher_worse", None, "nearest", "Stress at the prompt."),
    _I("irritable", "higher_worse", None, "nearest", "Irritability at the prompt."),
    _I("anxious", "higher_worse", None, "nearest", "Anxiety at the prompt."),
    _I("restless", "higher_worse", None, "nearest", "Restlessness at the prompt."),
    _I("impulsive", "higher_worse", None, "nearest", "Impulsivity at the prompt."),
    _I("sleep_hours", "quantity", None, "nearest", "Reported hours slept; a quantity, not a rating."),
    _I("caffeine", "quantity", None, "same_day_mean", "Caffeinated drinks since the last prompt."),
    _I("study_meds_yes_no", "binary", (0, 1), "nearest", "Whether the study medication was taken that day."),
    _I("other_meds_yes_no", "binary", (0, 1), "nearest", "Whether other medication was taken that day."),
    _I("medication", "binary", (0, 1), "nearest", "Whether medication was taken, as reported at the prompt."),
    _I("activities", "category", None, "nearest", "What the person was doing: a coded label, not a magnitude."),
)}


def item_catalogue(declared: Mapping[str, EMAItem | str | dict] | None = None, *,
                   base: Mapping[str, EMAItem] | None = None) -> dict[str, EMAItem]:
    """The default items overlaid with a study's own declarations.

    ``declared`` maps item name to an :class:`EMAItem`, a direction string, or
    a dict of :class:`EMAItem` fields; partial declarations update the default
    entry (``{"stress": {"scale": (1, 7)}}`` keeps its direction).
    """
    out = dict(DEFAULT_ITEMS if base is None else base)
    for name, spec in (declared or {}).items():
        prior = out.get(name, EMAItem(name))
        if isinstance(spec, EMAItem):
            out[name] = replace(spec, name=name)
        elif isinstance(spec, str):
            out[name] = replace(prior, direction=spec)
        else:
            out[name] = replace(prior, **spec)
    return out


# ---- reading ------------------------------------------------------------------------------------------------

TIME_COLUMNS = ("timestamp", "datetime", "completed_at", "responded_at", "prompt_time", "submitted_at")
DATE_PREFIXES = ("experiment_date", "ema_date", "survey_date", "response_date", "date")
CLOCK_PREFIXES = ("experiment_time", "ema_time", "survey_time", "response_time", "time_of_day", "time")
SUBJECT_COLUMNS = ("subject", "subject_id", "participant", "participant_id", "user_id")
ADMIN_COLUMNS = ("record_id", "redcap_event_name", "redcap_repeat_instrument", "redcap_repeat_instance",
                 "redcap_survey_identifier", "prompt_id", "notification_id", "device", "latitude", "longitude",
                 "trigger", "form", "version", "session", "session_id")
# REDCap adds a "<form>_complete" status (0/1/2, which would import as a plausible
# three-point scale), a survey "<form>_timestamp", and free-text notes fields.
_ADMIN_SUFFIX = re.compile(r"(_complete|_timestamp|_notes?|_details?|_comments?)(_[0-9a-f]{4,})?$", re.I)
_HASH = re.compile(r"_[0-9a-f]{6,}$", re.I)
_VERSION = re.compile(r"_v\d+$", re.I)


def clean_item_name(raw: str, form_prefix: str = "ema_") -> str:
    """``'ema_focus_v2_35af99'`` -> ``'focus'``.

    REDCap field names carry a form prefix, a version and a random hash. The
    hash changes whenever the instrument is rebuilt, so a measure named after
    it silently stops matching across exports; the stable middle is kept.
    """
    s = _VERSION.sub("", _HASH.sub("", str(raw).strip()))
    if form_prefix and s.lower().startswith(form_prefix.lower()) and len(s) > len(form_prefix):
        s = s[len(form_prefix):]
    s = re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_").lower()
    return s or str(raw)


def read_ema(path: str | Path, *, subject: str | None = None, items: Sequence[str] | None = None,
             catalogue: Mapping[str, EMAItem] | None = None, missing_codes: Iterable[float] = MISSING_CODES,
             tz: str | None = None, dayfirst: bool | None = None,
             subject_pattern: str = SUBJECT_PATTERN, form_prefix: str = "ema_") -> pd.DataFrame:
    """Read EMA responses (generic or REDCap-style export, file or folder) into long streams.

    Timestamp, in order of preference: a single timestamp column
    (:data:`TIME_COLUMNS`); a date column paired with a clock-time column,
    found by prefix because REDCap appends a hash (``experiment_date_v2_1aed9b``
    with ``experiment_time_v2_f9c327``); a date column alone (day resolution,
    which only day-scale alignment rules can use, with a warning). Slash dates
    are read day- or month-first as the column's own values settle it (see
    :func:`~precisionwear.io._common.parse_timestamps`), so one subject's
    ``7/13/26`` and another's ``2026-07-12`` both land correctly.

    Subject id: ``subject`` if given, else a subject column, else the file name
    or folder by ``subject_pattern``, else REDCap's ``record_id``. The record
    id comes last because it is the project's own record number, which need
    not be the study's participant id; when an export is named after the
    participant, that name is the id the rest of the study uses.

    Items: ``items`` if given (raw column names), else every column with
    numeric content that is not structural or administrative (record ids,
    REDCap ``_complete`` flags, notes). Names are cleaned with
    :func:`clean_item_name`.

    Missing-data codes (``99``, ``999``, ``-99``...) are removed where they lie
    outside the item's declared ``scale``, or, without a scale, where they are
    more than twice the largest other response in the column (on a 1-5 rating
    99 is a code; on a 0-100 slider it is an answer). Declare scales to make
    this exact rather than inferred. On a 1-5 scale a single 99 moves a person's mean by four points
    and nothing about the number looks wrong, so each removal is reported.
    Responses outside a declared scale are dropped, not clipped: an
    out-of-range value is a coding error, and clipping would bury it.
    """
    path = Path(path)
    cat = DEFAULT_ITEMS if catalogue is None else catalogue
    if path.is_dir():
        files = sorted(f for f in path.rglob("*.csv") if not f.name.startswith((".", "~$")))
        if not files:
            raise FileNotFoundError(f"no CSV files under {path}")
        frames = []
        for f in files:
            try:
                frames.append(_read_one(f, path, subject, items, cat, missing_codes, tz, dayfirst,
                                        subject_pattern, form_prefix))
            except ValueError as e:
                warnings.warn(f"skipped {f.name}: {e}", ReaderWarning, stacklevel=2)
        return finish_streams(frames, str(path))
    if not path.is_file():
        raise FileNotFoundError(f"not a file or folder: {path}")
    return finish_streams([_read_one(path, None, subject, items, cat, missing_codes, tz, dayfirst,
                                     subject_pattern, form_prefix)], str(path))


def _read_one(path: Path, root: Path | None, subject: str | None, items: Sequence[str] | None,
              cat: Mapping[str, EMAItem], missing_codes: Iterable[float], tz: str | None,
              dayfirst: bool | None, subject_pattern: str, form_prefix: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False).replace({"": np.nan})
    if df.empty:
        return pd.DataFrame()
    ts, used = _timestamps(df, path, tz, dayfirst)
    lower = {c: c.lower() for c in df.columns}
    sub_col = next((c for c in df.columns if lower[c] in SUBJECT_COLUMNS), None)
    if subject is not None:
        subj: str | pd.Series = str(subject)
    elif sub_col is not None:
        subj = df[sub_col].astype(str).str.strip()
    elif (found := subject_from_path(path, subject_pattern, root)) is not None:
        subj = found
    elif "record_id" in lower.values():
        sub_col = next(c for c in df.columns if lower[c] == "record_id")
        subj = df[sub_col].astype(str).str.strip()
    else:
        raise ValueError(f"no subject id for {path.name}: no subject column, nothing in the name matches "
                         f"{subject_pattern!r} and no record_id; pass subject=")
    used.add(sub_col)

    if items is None:
        candidates = [c for c in df.columns if c not in used and lower[c] not in ADMIN_COLUMNS
                      and not _ADMIN_SUFFIX.search(c)]
        items = [c for c in candidates if pd.to_numeric(df[c], errors="coerce").notna().any()]
    if not items:
        raise ValueError(f"no numeric item columns in {path.name}; name them with items= if responses are "
                         "coded as text")

    frames = []
    for col in items:
        name = clean_item_name(col, form_prefix)
        v = _drop_missing(pd.to_numeric(df[col], errors="coerce"), cat.get(name), set(missing_codes),
                          f"{path.name}:{name}")
        frames.append(pd.DataFrame({"subject": subj, "timestamp": ts.to_numpy(), "modality": MODALITY,
                                    "measure": name, "value": v.to_numpy(float)}))
    out = pd.concat(frames, ignore_index=True)
    return out[out["value"].notna()]


def _timestamps(df: pd.DataFrame, path: Path, tz: str | None, dayfirst: bool | None) -> tuple[pd.Series, set]:
    cols = list(df.columns)
    low = [c.lower() for c in cols]
    single = next((c for c, lc in zip(cols, low) if lc in TIME_COLUMNS), None)
    if single is not None:
        return parse_timestamps(df[single], tz=tz, dayfirst=dayfirst, label=f"{path.name}:{single}"), {single}
    date = next((c for p in DATE_PREFIXES for c, lc in zip(cols, low) if lc.startswith(p)), None)
    if date is None:
        raise ValueError(f"no timestamp in {path.name}: looked for {TIME_COLUMNS} and for a date column "
                         f"starting {DATE_PREFIXES} (with an optional clock column)")
    day = parse_timestamps(df[date], tz=None, dayfirst=dayfirst, label=f"{path.name}:{date}").dt.normalize()
    clock = next((c for p in CLOCK_PREFIXES for c, lc in zip(cols, low)
                  if lc.startswith(p) and c != date), None)
    if clock is None:
        warnings.warn(f"{path.name}: only a date ({date}) and no clock time; responses sit at midnight and only "
                      "day-scale alignment rules (same_day_mean, daily_sum) are meaningful for them.",
                      ReaderWarning, stacklevel=4)
        return day, {date}
    hm = parse_clock(df[clock])
    n_bad = int((day.notna() & hm.isna()).sum())
    if n_bad:
        warnings.warn(f"{path.name}: {n_bad} response(s) have a date but no readable time in {clock} and were "
                      "dropped.", ReaderWarning, stacklevel=4)
    return day + hm, {date, clock}


def _drop_missing(v: pd.Series, item: EMAItem | None, codes: set[float], label: str) -> pd.Series:
    v = v.copy()
    finite = v.dropna()
    if finite.empty:
        return v
    if item is not None and item.scale is not None:
        lo, hi = item.scale
        out = (v < lo) | (v > hi)
        coded = out & v.isin(codes)
        if coded.any():
            warnings.warn(f"{label}: {int(coded.sum())} response(s) coded {_codes(v[coded])} treated as "
                          f"missing (outside the item's scale {lo:g}-{hi:g}).", ReaderWarning, stacklevel=5)
        if (out & ~coded).any():
            warnings.warn(f"{label}: {int((out & ~coded).sum())} response(s) outside {lo:g}-{hi:g} dropped as "
                          "coding errors.", ReaderWarning, stacklevel=5)
        v[out] = np.nan
        return v
    others = finite[~finite.isin(codes)]
    if others.empty:
        return v
    lo, hi = others.min(), others.max()
    coded = v.isin(codes) & (v.abs() > 2 * others.abs().max())
    if coded.any():
        warnings.warn(f"{label}: {int(coded.sum())} response(s) coded {_codes(v[coded])} treated as missing; "
                      f"the other responses run {lo:g}-{hi:g}, so these are not-applicable codes. Declare the "
                      "item's scale to decide this exactly.", ReaderWarning, stacklevel=5)
        v[coded] = np.nan
    return v


def _codes(v: pd.Series) -> str:
    return ", ".join(f"{x:g}" for x in sorted(v.unique()))


# ---- compliance ---------------------------------------------------------------------------------------------

@dataclass
class Compliance:
    """Answered against scheduled prompts.

    ``daily`` has one row per subject per study day (days with no answer at
    all included, which is the point): subject, date, answered, scheduled,
    rate. ``subjects`` summarises per subject: days, answered, scheduled,
    rate, days_with_none.
    """
    daily: pd.DataFrame
    subjects: pd.DataFrame


def compliance(ema: pd.DataFrame, scheduled_per_day: int | Mapping[str, int], *,
               start: Mapping[str, object] | None = None, end: Mapping[str, object] | None = None) -> Compliance:
    """Prompts answered over prompts scheduled, per day and per subject.

    A prompt counts as answered when at least one item was answered at that
    timestamp. The study period of each subject runs from ``start[subject]``
    to ``end[subject]`` (dates, inclusive); by default from the first to the
    last day with any answer, which cannot see silence before the first or
    after the last answer, so pass the enrolment dates where they are known.
    Rates above 1 (more answers than scheduled, e.g. self-initiated entries)
    are reported as they are, not capped.
    """
    e = ema[ema["modality"] == MODALITY] if "modality" in ema else ema
    e = e[e["value"].notna()].assign(subject=lambda d: d["subject"].astype(str))
    prompts = e.drop_duplicates(["subject", "timestamp"])
    counts = prompts.groupby(["subject", prompts["timestamp"].dt.normalize().rename("date")]).size()
    rows = []
    for subj in sorted(set(e["subject"]) | set(start or {}) | set(end or {})):
        have = counts.loc[subj] if subj in counts.index.get_level_values(0) else pd.Series(dtype=int)
        lo = pd.Timestamp((start or {}).get(subj, have.index.min() if len(have) else pd.NaT)).normalize()
        hi = pd.Timestamp((end or {}).get(subj, have.index.max() if len(have) else pd.NaT)).normalize()
        if pd.isna(lo) or pd.isna(hi):
            continue
        days = pd.date_range(lo, hi, freq="D")
        sched = scheduled_per_day[subj] if isinstance(scheduled_per_day, Mapping) else scheduled_per_day
        answered = have.reindex(days, fill_value=0).to_numpy()
        rows.append(pd.DataFrame({"subject": subj, "date": days, "answered": answered, "scheduled": int(sched)}))
    daily = (pd.concat(rows, ignore_index=True) if rows else
             pd.DataFrame(columns=["subject", "date", "answered", "scheduled"]))
    daily["rate"] = daily["answered"] / daily["scheduled"].where(daily["scheduled"] > 0)
    subjects = daily.groupby("subject").agg(days=("date", "size"), answered=("answered", "sum"),
                                            scheduled=("scheduled", "sum"),
                                            days_with_none=("answered", lambda a: int((a == 0).sum())))
    subjects["rate"] = subjects["answered"] / subjects["scheduled"].where(subjects["scheduled"] > 0)
    return Compliance(daily=daily, subjects=subjects.reset_index())


# ---- direction and composites -------------------------------------------------------------------------------

def reverse_code(values: np.ndarray | pd.Series, scale: tuple[float, float]) -> np.ndarray | pd.Series:
    """``low + high - x``: the same response on a scale pointing the other way."""
    lo, hi = scale
    return lo + hi - values


def orient(ema: pd.DataFrame, catalogue: Mapping[str, EMAItem] | None = None, *,
           toward: Literal["higher_better", "higher_worse"] = "higher_better") -> pd.DataFrame:
    """Reverse-code the rating items that point the other way from ``toward``.

    Only rating items with a declared ``scale`` can be reverse-coded; others
    are returned unchanged. Reversed items are renamed ``<item>_r`` so the
    recoded value can never be mistaken for the raw one.
    """
    cat = DEFAULT_ITEMS if catalogue is None else catalogue
    other = "higher_worse" if toward == "higher_better" else "higher_better"
    out = ema.copy()
    for name, item in cat.items():
        if item.direction != other:
            continue
        m = out["measure"] == name
        if not m.any():
            continue
        if item.scale is None:
            raise UnknownDirectionError(f"{name!r} points {other} but has no declared scale, so it cannot be "
                                        f"reverse-coded; declare it, e.g. item_catalogue({{{name!r}: "
                                        "{'scale': (1, 5)}})")
        out.loc[m, "value"] = reverse_code(out.loc[m, "value"], item.scale)
        out.loc[m, "measure"] = f"{name}_r"
    return out


def composite(ema: pd.DataFrame, items: Sequence[str], name: str, *,
              catalogue: Mapping[str, EMAItem] | None = None,
              toward: Literal["higher_better", "higher_worse"] = "higher_better",
              standardise: bool = False, min_items: int | None = None) -> pd.DataFrame:
    """A per-prompt composite of rating items, all oriented the same way.

    Parameters
    ----------
    ema
        Long EMA streams.
    items
        Item names to combine.
    name
        Measure name of the composite.
    toward
        Direction the composite points. Items pointing the other way are
        reverse-coded on their declared scale (or, with ``standardise``,
        negated after standardising).
    standardise
        z-score each item over all its responses before combining. Required
        when the items are on different scales, since a 0-100 slider would
        otherwise outweigh a 1-5 rating twenty-five-fold.
    min_items
        Fewest answered items a prompt needs; default all of them, so that a
        composite never silently becomes a different mix of items from one
        prompt to the next.

    Raises
    ------
    UnknownDirectionError
        An item's direction is ``unknown``, or it is not a rating (quantity,
        binary, category), or items with different or undeclared scales are
        combined without ``standardise``.
    """
    cat = DEFAULT_ITEMS if catalogue is None else catalogue
    unknown = [i for i in items if cat.get(i, EMAItem(i)).direction == "unknown"]
    if unknown:
        raise UnknownDirectionError(f"direction of {unknown} is not declared; whether higher means better or "
                                    "worse decides whether they add to or cancel the composite. Declare it with "
                                    f"item_catalogue({{{unknown[0]!r}: 'higher_better' | 'higher_worse'}}).")
    not_rating = {i: cat[i].direction for i in items if cat[i].direction not in ("higher_better", "higher_worse")}
    if not_rating:
        raise UnknownDirectionError(f"{not_rating} are not ratings; a count, a yes/no or a category has no place "
                                    "in an average of ratings.")
    scales = {i: cat[i].scale for i in items}
    if not standardise and (None in scales.values() or len(set(scales.values())) > 1):
        raise UnknownDirectionError(f"items have different or undeclared scales {scales}; declare one common "
                                    "scale or pass standardise=True.")
    e = ema[ema["measure"].isin(items)]
    W = e.pivot_table(index=["subject", "timestamp"], columns="measure", values="value", aggfunc="mean")
    W = W.reindex(columns=list(items))
    for i in items:
        flip = cat[i].direction != toward
        if standardise:
            z = (W[i] - W[i].mean()) / W[i].std(ddof=1)
            W[i] = -z if flip else z
        elif flip:
            W[i] = reverse_code(W[i], cat[i].scale)
    need = len(items) if min_items is None else min_items
    n = W.notna().sum(axis=1)
    value = W.mean(axis=1).where(n >= need)
    out = value.rename("value").reset_index().dropna(subset=["value"])
    return out.assign(modality=MODALITY, measure=name)[["subject", "timestamp", "modality", "measure", "value"]]
