"""Per-person multivariate time series on a regular grid, built from a Study.

Dynamic models need observations that are a known number of steps apart. Dense
sampling studies rarely deliver that: sessions are skipped, wristbands are not
worn, EMA prompts go unanswered. The functions here put each person's data on a
regular integer grid (session index or calendar day) with NaN where nothing was
observed, so that :func:`~precisionwear.dynamics._common.lagged_design` can keep
only the lagged pairs whose two time points both exist. Nothing is interpolated
across a gap unless explicitly asked for, and then only across short ones.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Iterator, Sequence

import numpy as np
import pandas as pd

from ..conventions import resolve_feature
from ..core import Study
from ._common import DataWarning, lagged_design


@dataclass
class PersonSeries:
    """One person's multivariate series on a regular grid.

    Attributes
    ----------
    subject : str
    values : ndarray, shape (T, K)
        Values after any detrending/standardisation, NaN where missing. Row
        ``t`` is grid step ``t`` after ``origin``.
    variables : list of str
    origin : object
        Grid label of row 0 (first session order or first calendar day).
    means, scales : ndarray, shape (K,)
        The person's raw means and the scale divided out by standardisation
        (ones when not standardised). Raw means are what between-person
        analyses need, whatever was done to ``values``.
    """
    subject: str
    values: np.ndarray
    variables: list[str]
    origin: object = 0
    means: np.ndarray = field(default=None)
    scales: np.ndarray = field(default=None)

    def __post_init__(self) -> None:
        self.values = np.asarray(self.values, float)
        K = self.values.shape[1]
        if self.means is None:
            self.means = np.nanmean(self.values, 0) if len(self.values) else np.full(K, np.nan)
        if self.scales is None:
            self.scales = np.ones(K)

    @property
    def T(self) -> int:
        """Grid length, missing steps included."""
        return self.values.shape[0]

    def n_pairs(self, p: int = 1) -> int:
        """Number of complete lag-``p`` design rows."""
        return lagged_design(self.values, p)[0].shape[0]


@dataclass
class Panel:
    """Several people's series over the same variables."""
    persons: list[PersonSeries]
    variables: list[str]
    time_unit: str = "step"

    def __iter__(self) -> Iterator[PersonSeries]:
        return iter(self.persons)

    def __len__(self) -> int:
        return len(self.persons)

    def __getitem__(self, subject: str) -> PersonSeries:
        for s in self.persons:
            if s.subject == subject:
                return s
        raise KeyError(subject)

    @property
    def subjects(self) -> list[str]:
        return [s.subject for s in self.persons]

    def to_frame(self) -> pd.DataFrame:
        """Long-by-time table: subject, t, one column per variable."""
        return pd.concat([pd.DataFrame(s.values, columns=self.variables).assign(subject=s.subject, t=np.arange(s.T))
                          for s in self.persons], ignore_index=True)[["subject", "t", *self.variables]]

    def summary(self) -> pd.DataFrame:
        """Grid length, observed rows and complete lag-1 pairs per person."""
        return pd.DataFrame({"subject": self.subjects,
                             "T": [s.T for s in self],
                             "complete_rows": [int(np.isfinite(s.values).all(1).sum()) for s in self],
                             "lag1_pairs": [s.n_pairs(1) for s in self]})


def daily_table(study: Study, *, measures: Sequence[str] | None = None, modalities: Sequence[str] | None = None,
                agg: str = "mean", min_count: int = 1, day_start_hour: int = 0,
                include_features: bool = True) -> pd.DataFrame:
    """Aggregate streams to calendar days and join session features by day.

    Parameters
    ----------
    study : Study
    measures, modalities : sequence of str, optional
        Restrict streams (and features) to these; measures may be given as
        ``measure`` or ``modality:measure``.
    agg : str
        Any pandas groupby aggregation (``"mean"``, ``"median"``, ``"sum"``...).
    min_count : int
        Days with fewer raw observations of a measure than this are set to NaN
        rather than summarised from a handful of samples.
    day_start_hour : int
        Hour at which a "day" begins. Sleep logged at 02:00 belongs to the
        previous evening's day with ``day_start_hour=4``, for instance.
    include_features : bool
        Join :meth:`Study.wide` session features by the day of the session
        start (with the same ``day_start_hour``), averaging sessions that
        share a day.

    Returns
    -------
    DataFrame
        One row per subject x day: ``subject``, ``day`` and one
        ``modality:measure`` column per variable. Feed it to
        :func:`make_panel` with ``time="day"``.
    """
    parts = []
    s = study.streams
    if len(s):
        if modalities is not None:
            s = s[s.modality.isin(modalities)]
        col = s.modality + ":" + s.measure
        if measures is not None:
            keep = s.measure.isin(measures) | col.isin(measures)
            s, col = s[keep], col[keep]
        day = (s.timestamp - pd.Timedelta(hours=day_start_hour)).dt.floor("D")
        g = s.assign(col=col, day=day).groupby(["subject", "day", "col"])["value"]
        out = g.agg(agg).where(g.count() >= min_count).unstack("col")
        parts.append(out)
    if include_features and len(study.features):
        W = study.wide(measures=measures, modalities=modalities)
        if "start" not in W or W["start"].isna().all():
            raise ValueError("session start times are needed to place features on calendar days")
        W = W.assign(day=(pd.to_datetime(W["start"]) - pd.Timedelta(hours=day_start_hour)).dt.floor("D"))
        W = W.dropna(subset=["day"])
        value_cols = [c for c in W.columns if ":" in c]
        parts.append(W.groupby(["subject", "day"])[value_cols].mean())
    if not parts:
        raise ValueError("the study has neither streams nor features to tabulate")
    out = pd.concat(parts, axis=1)
    out = out.T.groupby(level=0).mean().T if out.columns.duplicated().any() else out
    out.columns.name = None
    return out.reset_index()


def _resolve(columns: Sequence[str], variables: Sequence[str]) -> list[str]:
    """Each variable as its column: a full ``modality:measure`` or an unambiguous bare measure."""
    labels = [c for c in columns if isinstance(c, str)]
    return [resolve_feature(labels, v) for v in variables]


def _grid_index(df: pd.DataFrame, time: str, subject: str) -> tuple[pd.Series, pd.Series]:
    """Integer grid step per row, counted from each subject's first time point."""
    if time in ("day", "start"):
        src = "day" if "day" in df else "start"
        if src not in df:
            raise KeyError(f"time={time!r} needs a 'day' or 'start' column")
        t = pd.to_datetime(df[src]).dt.floor("D")
        first = t.groupby(df[subject]).transform("min")
        return (t - first).dt.days, first
    if time not in df:
        raise KeyError(f"time column {time!r} not in data")
    t = pd.to_numeric(df[time], errors="coerce")
    if not np.allclose(t.dropna(), np.round(t.dropna())):
        raise ValueError(f"time column {time!r} must hold integer steps (session order, day number)")
    first = t.groupby(df[subject]).transform("min")
    return (t - first).round(), first


def _fill_short_gaps(x: np.ndarray, max_len: int) -> np.ndarray:
    """Linear interpolation across interior NaN runs of length <= max_len only."""
    x = x.copy()
    obs = np.flatnonzero(np.isfinite(x))
    if max_len < 1 or obs.size < 2:
        return x
    for a, b in zip(obs[:-1], obs[1:]):
        if 1 < b - a <= max_len + 1:
            x[a + 1:b] = np.interp(np.arange(a + 1, b), [a, b], [x[a], x[b]])
    return x


def _detrend(x: np.ndarray) -> np.ndarray:
    """Remove a least-squares line in grid time, keeping the mean."""
    t = np.arange(x.size, dtype=float)
    ok = np.isfinite(x)
    if ok.sum() < 3:
        return x
    slope = np.polyfit(t[ok], x[ok], 1)[0]
    return x - slope * (t - t[ok].mean())


def make_panel(data: Study | pd.DataFrame, variables: Sequence[str], *, time: str = "order",
               subject: str = "subject", standardise: bool = False, detrend: bool = False,
               interpolate_max: int = 0, min_pairs: int = 1) -> Panel:
    """Build per-person series on a regular grid.

    Parameters
    ----------
    data : Study or DataFrame
        A Study (its :meth:`~precisionwear.Study.wide` table is used) or any
        wide table with a subject column, a time column and the variables,
        e.g. the output of :func:`daily_table`.
    variables : sequence of str
        Columns to model; ``"sleep_hours"`` resolves to ``"wristband:sleep_hours"``
        when unambiguous. Their order fixes the order of every matrix downstream.
    time : str
        ``"order"`` (session index), ``"day"`` or its synonym ``"start"``
        (calendar day from a ``day`` or ``start`` column, as ``time="start"``
        means elsewhere in the package) or the name of any integer-valued
        column. Missing
        steps become NaN rows, so a skipped session or an unworn day is a gap,
        not a silent contraction of the time axis.
    standardise : bool
        Z-score each variable within person. Puts lagged coefficients on a
        common scale across people and variables, at the cost of removing
        differences in within-person variance. Raw means are kept in
        :attr:`PersonSeries.means` either way.
    detrend : bool
        Remove each person's linear trend per variable first. A shared slow
        drift otherwise shows up as strong autoregression and spurious
        cross-lagged effects (two trending series "predict" each other).
    interpolate_max : int
        Fill interior gaps of at most this many steps by linear interpolation.
        The default 0 never interpolates. Interpolated points are not
        observations: they inflate autocorrelation and lagged-pair counts, so
        keep this at 0 or 1.
    min_pairs : int
        People with fewer complete lag-1 pairs are dropped with a warning.

    Returns
    -------
    Panel
    """
    df = data.wide() if isinstance(data, Study) else data.copy()
    cols = _resolve(list(df.columns), variables)
    df = df.dropna(subset=cols, how="all")
    step, first = _grid_index(df, time, subject)
    df = df.assign(_t=step.astype("Int64"), _first=first).dropna(subset=["_t"])
    df[subject] = df[subject].astype(str)
    dup = df.duplicated([subject, "_t"], keep=False)
    if dup.any():
        warnings.warn(f"{int(dup.sum())} rows share a subject and {time} step; they are averaged",
                      DataWarning, stacklevel=2)
    persons, dropped = [], []
    for sid, g in df.groupby(subject, sort=True):
        g = g.groupby("_t").agg({**{c: "mean" for c in cols}, "_first": "first"})
        T = int(g.index.max()) + 1
        V = np.full((T, len(cols)), np.nan)
        V[g.index.to_numpy(int)] = g[cols].to_numpy(float)
        raw_means = np.nanmean(V, 0)
        V = np.column_stack([_fill_short_gaps(v, interpolate_max) for v in V.T])
        if detrend:
            V = np.column_stack([_detrend(v) for v in V.T])
        scales = np.ones(len(cols))
        if standardise:
            sd = np.nanstd(V, 0, ddof=1)
            if not np.all(np.isfinite(sd) & (sd > 0)):
                dropped.append((sid, "a variable is constant or observed once"))
                continue
            V = (V - np.nanmean(V, 0)) / sd
            scales = sd
        s = PersonSeries(str(sid), V, list(cols), origin=g["_first"].iloc[0], means=raw_means, scales=scales)
        if s.n_pairs(1) < min_pairs:
            dropped.append((sid, f"{s.n_pairs(1)} complete lag-1 pairs"))
            continue
        persons.append(s)
    if dropped:
        warnings.warn("dropped " + "; ".join(f"{s} ({why})" for s, why in dropped), DataWarning, stacklevel=2)
    return Panel(persons, list(cols), time_unit="day" if time in ("day", "start") else time)
