"""Streams to session features, each measure by its own rule, with a coverage report.

Time zones
----------
Alignment is done on **naive local wall-clock time**, the clock the
participant lived by: sessions are logged on it, "the night before" is defined
on it, an 08:00 prompt is 08:00 where the person was. The readers in
:mod:`karun.io` already return that. Anything that still carries a zone
here (a session table parsed with offsets, a stream built by hand) has its
zone dropped *without conversion*, i.e. its own wall-clock time is kept, for
sessions and streams alike. This is consistent as long as each subject's
sessions and streams were recorded on the same local clock; it is wrong for a
device that logs in UTC while sessions are local, which is why such devices
must be read with ``tz=`` at the reader. Daylight-saving shifts are not
corrected: a window of "two hours before" is two hours of wall clock.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from ..core import FEATURE_COLUMNS, Study, normalise_sessions, normalise_streams
from ..errors import KarunWarning
from ..io.ema import DEFAULT_ITEMS, MODALITY as EMA, EMAItem
from ..io.wristband.measures import MEASURES
from .rules import Rule, rule

RuleSpec = str | Rule | Sequence[str | Rule]
_DAY = np.int64(86_400 * 10**9)
_HOUR = 3_600 * 10**9


class AlignmentWarning(KarunWarning):
    """A rule was corrected, or produced no data, or the session times cannot support it."""


@dataclass
class Alignment:
    """The result of :func:`align`.

    features
        Long features (``FEATURE_COLUMNS``), task ``"all"``: a stream value
        describes the session, not one task within it. Sessions that got no
        value are absent here and explained in ``coverage``.
    coverage
        One row per session x feature: subject, session, modality, measure,
        feature, rule, statistic, n_in_window, n_used, value, reason.
        ``reason`` is ``ok`` or why there is no value (``no start time``,
        ``no end time``, ``no readings for subject``, ``no readings in
        window``, ``all readings in window missing``). Read it: a rule that
        matches nothing produces a column of NaN that a model silently drops,
        and the result looks like an analysis rather than a missing file.
    """
    features: pd.DataFrame
    coverage: pd.DataFrame

    def summary(self) -> pd.DataFrame:
        """Per feature: rule, sessions with a value, sessions total, readings used, commonest gap."""
        c = self.coverage
        if c.empty:
            return pd.DataFrame(columns=["modality", "feature", "rule", "statistic", "sessions_with_value",
                                         "sessions_total", "readings_used", "main_reason_missing"])
        miss = c[c.reason != "ok"]
        reason = (miss.groupby(["modality", "feature"])["reason"].agg(lambda r: r.value_counts().index[0])
                  if len(miss) else pd.Series(dtype=object))
        g = c.groupby(["modality", "feature"], sort=False)
        out = g.agg(rule=("rule", "first"), statistic=("statistic", "first"),
                    sessions_with_value=("reason", lambda r: int((r == "ok").sum())),
                    sessions_total=("reason", "size"), readings_used=("n_used", "sum"))
        out["main_reason_missing"] = reason.reindex(out.index)
        return out.reset_index()


def default_rule(modality: str, measure: str, items: Mapping[str, EMAItem] | None = None) -> str:
    """The rule a measure gets unless the study overrides it.

    Canonical wristband measures carry their own; EMA items take theirs from
    the item catalogue, and an undeclared EMA item gets ``nearest``: it is
    answered at whatever hour suited the person, and a two-hour pre-session
    window is the wrong shape for that and halves coverage. Anything else is
    most likely a state-like sensor channel, and gets ``during``: the
    wristband is assumed to be worn while the session is recorded. (In
    :func:`align`, a sensor measure with about one reading per day, such as a
    nightly HRV summary, gets ``previous_night`` instead, and when no session
    has an end time ``during`` falls back to ``presession``.)
    """
    if modality == EMA:
        item = (DEFAULT_ITEMS if items is None else items).get(measure)
        return item.default_rule if item is not None else "nearest"
    m = MEASURES.get(measure)
    return m.default_rule if m is not None else "during"


def _adjust(rule_id: str, modality: str, has_end: bool, daily: bool) -> str:
    if rule_id in ("during", "presession") and daily and modality != EMA:
        return "previous_night"
    if rule_id == "during" and not has_end:
        return "presession"
    return rule_id


def effective_default(modality: str, measure: str, readings: pd.DataFrame | None = None,
                      sessions: pd.DataFrame | None = None, items: Mapping[str, EMAItem] | None = None) -> str:
    """The rule :func:`align` will use for a measure the study does not override, given its data.

    :func:`default_rule` adjusted as ``align`` adjusts it: a sensor measure
    with about one reading per day gets ``previous_night``, and ``during``
    becomes ``presession`` when no session has an end time.
    """
    base = default_rule(modality, measure, items)
    daily = False
    if readings is not None and len(readings):
        g = readings.assign(timestamp=pd.to_datetime(readings["timestamp"], errors="coerce"))
        daily = _one_per_day(g)
    has_end = True
    if sessions is not None and len(sessions):
        has_end = "end" in sessions and bool(pd.to_datetime(sessions["end"], errors="coerce").notna().any())
    return _adjust(base, modality, has_end, daily)


def align(data: Study | pd.DataFrame, sessions: pd.DataFrame | None = None,
          rules: Mapping[str, RuleSpec] | None = None, *, items: Mapping[str, EMAItem] | None = None,
          measures: Sequence[str] | None = None, add: bool = False) -> Alignment:
    """Reduce every stream measure to one value per subject x session.

    Parameters
    ----------
    data
        A :class:`~karun.Study` (its streams and sessions are used) or
        a long streams table.
    sessions
        Sessions table (subject, session, start, end, ...). Required with a
        streams table; overrides the study's otherwise. A session spanning
        several tasks is aligned once, from its earliest start to its latest
        end: all its tasks share the same pre-session state, and three copies
        of one number would invite reading them as three measurements.
    rules
        Per-measure overrides of :func:`default_rule`, keyed by ``measure`` or
        ``"modality:measure"`` (the latter wins). A value is a rule id, a
        :class:`Rule` (e.g. ``rule("presession", window=(-1, 0))``) or a list
        of them; with more than one rule, features are named
        ``<measure>_<rule id>``.
    items
        EMA item catalogue for default rules (default
        :data:`~karun.io.ema.DEFAULT_ITEMS`).
    measures
        Restrict to these measures.
    add
        With a Study, also append the features to it.

    Warns
    -----
    AlignmentWarning
        A count measure was given an averaging rule (it is summed instead);
        a feature got no value in any session; an hour-scale rule is used
        while every session start sits at midnight (times known only to the
        day), or on a stream with about one reading per day (a nightly
        summary under a pre-session window).

    Raises
    ------
    ValueError
        A rule would sum a measure the catalogue says must be averaged.
    """
    study = data if isinstance(data, Study) else None
    streams = study.streams if study is not None else data
    sessions = sessions if sessions is not None else (study.sessions if study is not None else None)
    if sessions is None:
        raise ValueError("align needs a sessions table when given streams rather than a Study")
    sessions = sessions.assign(**{c: _naive(pd.to_datetime(sessions[c], errors="coerce"))
                                  for c in ("start", "end") if c in sessions})
    streams = streams.assign(timestamp=_naive(pd.to_datetime(streams["timestamp"], errors="coerce")))
    streams, sessions = normalise_streams(streams), normalise_sessions(sessions)
    if measures is not None:
        streams = streams[streams["measure"].isin(measures)]
    U = _session_spans(sessions)

    cov = []
    for (modality, measure), g in streams.groupby(["modality", "measure"], sort=True):
        specs = _resolve(rules or {}, modality, measure, items, has_end=bool(U["end"].notna().any()),
                         daily=_one_per_day(g))
        for r in specs:
            feature = measure if len(specs) == 1 else f"{measure}_{r.id}"
            stat = _statistic(r, measure)
            _warn_if_coarse(U, r, feature)
            _warn_if_sparse(g, r, feature)
            c = _align_one(g, U, r, stat).assign(modality=modality, measure=measure, feature=feature,
                                                 rule=r.id, statistic=stat)
            cov.append(c)
            if not (c.reason == "ok").any():
                common = c.reason.value_counts().index[0] if len(c) else "no sessions"
                warnings.warn(f"{modality}:{feature} got no value in any session (rule {r.id!r}; mostly "
                              f"'{common}'). Check the session times and the rule.", AlignmentWarning, stacklevel=2)
    columns = ["subject", "session", "modality", "measure", "feature", "rule", "statistic", "n_in_window",
               "n_used", "value", "reason"]
    coverage = pd.concat(cov, ignore_index=True)[columns] if cov else pd.DataFrame(columns=columns)
    ok = coverage[coverage.reason == "ok"]
    features = pd.DataFrame({"subject": ok.subject, "session": ok.session, "task": "all", "modality": ok.modality,
                             "measure": ok.feature, "value": ok.value.astype(float)})[FEATURE_COLUMNS]
    features = features.reset_index(drop=True)
    if add and study is not None and len(features):
        study.add_features(features)
    return Alignment(features=features, coverage=coverage)


# ---- internals ----------------------------------------------------------------------------------------------

def _naive(t: pd.Series) -> pd.Series:
    if isinstance(t.dtype, pd.DatetimeTZDtype):
        t = t.dt.tz_localize(None)
    return t.astype("datetime64[ns]")


def _session_spans(sessions: pd.DataFrame) -> pd.DataFrame:
    return (sessions.groupby(["subject", "session"], sort=False)
            .agg(start=("start", "min"), end=("end", "max")).reset_index())


def _resolve(rules: Mapping[str, RuleSpec], modality: str, measure: str,
             items: Mapping[str, EMAItem] | None, has_end: bool = True, daily: bool = False) -> list[Rule]:
    spec = rules.get(f"{modality}:{measure}", rules.get(measure))
    if spec is None:
        base = default_rule(modality, measure, items)
        spec = _adjust(base, modality, has_end, daily)
        if spec != base and spec == "previous_night":
            warnings.warn(f"{measure} has about one reading per day (a nightly or daily summary), so its default "
                          f"'{base}' window would miss most sessions; using 'previous_night' instead. Choose a rule "
                          "explicitly to override.", AlignmentWarning, stacklevel=4)
        elif spec != base:
            warnings.warn(f"{measure}: no session has an end time, so the default 'during' window cannot be "
                          "used; falling back to 'presession' (the two hours before the start). Give session "
                          "ends, or choose a rule explicitly.", AlignmentWarning, stacklevel=4)
    specs = [spec] if isinstance(spec, (str, Rule)) else list(spec)
    return [rule(s) for s in specs]


def _statistic(r: Rule, measure: str) -> str:
    """The statistic actually used, with the sum-versus-mean pairing enforced."""
    m = MEASURES.get(measure)
    if r.statistic == "aggregate":
        return m.aggregation if m is not None else "mean"
    if m is None:
        return r.statistic
    if m.kind == "count" and r.statistic in ("mean", "median"):
        warnings.warn(f"{measure} is a count but rule {r.id!r} would average it, which reports a typical "
                      "interval rather than the total; summing instead.", AlignmentWarning, stacklevel=4)
        return "sum"
    if r.statistic == "sum" and m.aggregation == "mean":
        raise ValueError(f"rule {r.id!r} sums {measure}, a {m.kind} measure that must be averaged; a sum of "
                         "heart-rate or temperature readings grows with the sampling rate, not the physiology.")
    return r.statistic


def _warn_if_coarse(U: pd.DataFrame, r: Rule, feature: str) -> None:
    starts = U["start"].dropna()
    if r.hour_scale and len(starts) and (starts == starts.dt.normalize()).all():
        warnings.warn(f"{feature} uses the hour-scale rule {r.id!r}, but every session starts at midnight, so the "
                      "session times are only known to the day. The window will pick readings near a nominal "
                      "time, not the real one; supply real start times or use a day-scale rule.",
                      AlignmentWarning, stacklevel=4)


def _one_per_day(g: pd.DataFrame) -> bool:
    """About one reading per subject-day: a nightly or daily summary rather than a sensor stream."""
    if g.empty:
        return False
    return bool(g.groupby(["subject", g["timestamp"].dt.normalize()]).size().median() <= 1)


def _warn_if_sparse(g: pd.DataFrame, r: Rule, feature: str) -> None:
    """A once-a-day summary under an hour-scale window matches only the days it happens to be stamped near."""
    if not r.hour_scale or r.statistic in ("nearest", "last"):
        return
    per_day = g.groupby(["subject", g["timestamp"].dt.normalize()]).size().median()
    if per_day <= 1:
        warnings.warn(f"{feature} has about one reading per day (a daily or nightly summary?) but uses the "
                      f"hour-scale rule {r.id!r}, which only catches days when the summary is stamped inside the "
                      "window. Consider 'previous_night', 'previous_day' or 'last'.", AlignmentWarning,
                      stacklevel=4)


def _bounds(r: Rule, start: np.ndarray, end: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Window ``[lo, hi)`` in int64 ns for each session (NaT propagates as a huge negative)."""
    day = start - start % _DAY
    w0, w1 = (np.int64(r.window[0] * _HOUR), np.int64(r.window[1] * _HOUR)) if r.window else (0, 0)
    if r.anchor == "start":
        return start + w0, start + w1
    if r.anchor == "end":
        return end + w0, end + w1
    if r.anchor == "session":
        return start, end
    if r.anchor == "day":
        return day, day + _DAY
    if r.anchor == "previous_day":
        return day - _DAY, day
    if r.anchor == "night":
        return day - _DAY + np.int64(r.evening_hour * _HOUR), start
    if r.anchor == "days_before":
        return day - r.days * _DAY, day
    raise ValueError(f"unknown anchor {r.anchor!r}")


def _align_one(g: pd.DataFrame, U: pd.DataFrame, r: Rule, stat: str) -> pd.DataFrame:
    """Coverage rows (with values) for one measure under one rule, for every session."""
    out = U[["subject", "session"]].copy()
    n_in = np.zeros(len(U), int)
    n_used = np.zeros(len(U), int)
    value = np.full(len(U), np.nan)
    reason = np.full(len(U), "no readings for subject", dtype=object)
    start_nat, end_nat = U["start"].isna().to_numpy(), U["end"].isna().to_numpy()
    by_subject = {s: d.sort_values("timestamp") for s, d in g.groupby("subject")}

    for subj, idx in U.groupby("subject").indices.items():
        d = by_subject.get(subj)
        if d is None:
            continue
        t = d["timestamp"].to_numpy("datetime64[ns]").astype(np.int64)
        v = d["value"].to_numpy(float)
        start = U["start"].to_numpy("datetime64[ns]")[idx].astype(np.int64)
        end = U["end"].to_numpy("datetime64[ns]")[idx].astype(np.int64)
        lo, hi = _bounds(r, start, end)
        inclusive = stat in ("nearest", "last")
        n_in[idx] = np.maximum(np.searchsorted(t, hi, "right" if inclusive else "left")
                               - np.searchsorted(t, lo, "left"), 0)
        f = np.isfinite(v)
        val, used = _reduce(t[f], v[f], lo, hi, start, stat, r)
        value[idx], n_used[idx] = val, used
        reason[idx] = np.where(n_in[idx] == 0, "no readings in window",
                               np.where(used == 0, "all readings in window missing", "ok"))

    needs_end = r.anchor in ("end", "session")
    reason = np.where(start_nat, "no start time", np.where(needs_end & end_nat, "no end time", reason))
    bad = reason != "ok"
    value[bad], n_in[start_nat], n_used[bad] = np.nan, 0, 0
    return out.assign(n_in_window=n_in, n_used=n_used, value=value, reason=reason)


def _reduce(t: np.ndarray, v: np.ndarray, lo: np.ndarray, hi: np.ndarray, start: np.ndarray, stat: str,
            r: Rule) -> tuple[np.ndarray, np.ndarray]:
    """Value and number of finite readings used, per session."""
    if t.size == 0:
        return np.full(lo.size, np.nan), np.zeros(lo.size, int)
    if stat == "nearest":
        j = np.searchsorted(t, start)
        before, after = np.clip(j - 1, 0, t.size - 1), np.clip(j, 0, t.size - 1)
        db = np.where(j > 0, start - t[before], np.iinfo(np.int64).max)
        da = np.where(j < t.size, t[after] - start, np.iinfo(np.int64).max)
        k = np.where(db <= da, before, after)          # a tie goes to the earlier reading
        ok = (t[k] >= lo) & (t[k] <= hi)
        return np.where(ok, v[k], np.nan), ok.astype(int)
    if stat == "last":
        k = np.searchsorted(t, start, "right") - 1
        kk = np.clip(k, 0, t.size - 1)
        ok = (k >= 0) & (t[kk] >= lo)
        return np.where(ok, v[kk], np.nan), ok.astype(int)
    if r.anchor == "days_before":
        return _rolling(t, v, lo, hi, stat)
    i0, i1 = np.searchsorted(t, lo, "left"), np.searchsorted(t, hi, "left")
    n = np.maximum(i1 - i0, 0)
    if stat == "median":
        val = np.array([np.median(v[a:b]) if b > a else np.nan for a, b in zip(i0, i1)])
        return val, n
    cs = np.concatenate([[0.0], np.cumsum(v)])
    total = cs[i1] - cs[i0]
    with np.errstate(invalid="ignore", divide="ignore"):
        val = total if stat == "sum" else total / n
    return np.where(n > 0, val, np.nan), n


def _rolling(t: np.ndarray, v: np.ndarray, lo: np.ndarray, hi: np.ndarray, stat: str) -> tuple[np.ndarray, np.ndarray]:
    """Mean of daily values (each day summed or averaged by ``stat``) over ``[lo, hi)``."""
    day = t - t % _DAY
    daily = pd.Series(v).groupby(day).agg("sum" if stat == "sum" else "mean")
    d, dv = daily.index.to_numpy(np.int64), daily.to_numpy(float)
    i0, i1 = np.searchsorted(d, lo, "left"), np.searchsorted(d, hi, "left")
    n = np.maximum(i1 - i0, 0)
    cs = np.concatenate([[0.0], np.cumsum(dv)])
    with np.errstate(invalid="ignore", divide="ignore"):
        val = (cs[i1] - cs[i0]) / n
    return np.where(n > 0, val, np.nan), n
