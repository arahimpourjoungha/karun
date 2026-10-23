"""The study container every module reads from and writes to.

A dense-sampling multimodal study has three kinds of data, and they live at
three different time scales:

    streams   continuous or prompted observations with their own clock
              (wristband heart rate every minute, EMA prompts several times a
              day). Long format: subject, timestamp, modality, measure, value.
    sessions  the scheduled measurement occasions (a 45-minute brain session),
              one row each: subject, session, start, end, task, phase, order.
    features  one number per subject x session x measure, whatever produced it:
              an fNIRS region beta, EEG alpha power, the pre-session heart rate a
              stream was aligned to, the same-day EMA mood. Long format:
              subject, session, task, modality, measure, value.

plus **maps**: per-session multivariate patterns (channel maps, connectivity
matrices) kept as :class:`wnirs.analysis.SessionMeasure` lists, which is what
the reliability, fingerprinting and G-theory machinery consumes.

Streams become features through :mod:`precisionwear.align`; recordings become
features and maps through the modality modules (:mod:`precisionwear.fnirs`,
:mod:`precisionwear.eeg`). Every analysis then works on features or maps and
never needs to know which device produced them.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from wnirs.analysis import SessionMeasure

from .errors import PrecisionwearError

PARTICIPANT_COLUMNS = ["subject", "group"]
SESSION_COLUMNS = ["subject", "session", "start", "end", "task", "phase", "order"]
STREAM_COLUMNS = ["subject", "timestamp", "modality", "measure", "value"]
FEATURE_COLUMNS = ["subject", "session", "task", "modality", "measure", "value"]

MODALITIES = ("wristband", "ema", "fnirs", "eeg", "behaviour")


class SchemaError(PrecisionwearError, ValueError):
    """A table is missing a required column or has the wrong types."""


def _check(df: pd.DataFrame, columns: Sequence[str], name: str) -> pd.DataFrame:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise SchemaError(f"{name} is missing column(s) {missing}; required: {list(columns)}")
    return df


def empty(columns: Sequence[str]) -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype=object) for c in columns})


def normalise_sessions(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce a sessions table to canonical types; fill ``order`` from start time."""
    df = _check(df.copy(), ["subject", "session"], "sessions")
    for c in SESSION_COLUMNS:
        if c not in df:
            df[c] = np.nan
    df["subject"] = df["subject"].astype(str)
    df["session"] = df["session"].astype(str)
    df["start"] = pd.to_datetime(df["start"], errors="coerce")
    df["end"] = pd.to_datetime(df["end"], errors="coerce")
    df["task"] = df["task"].astype(object).where(df["task"].notna(), "all").astype(str)
    if df["order"].isna().all():
        # chronological rank within subject: start time first, then the
        # session label's number (so "S2" comes before "S10"); sessions with
        # neither share the last rank rather than being given an invented order
        t = df["start"].astype("datetime64[ns]")
        t_key = np.where(t.notna(), t.to_numpy("int64", na_value=0), np.iinfo(np.int64).max)
        n_key = pd.to_numeric(df["session"].str.extract(r"(\d+)", expand=False), errors="coerce")
        s = df.assign(_t=t_key, _n=n_key.fillna(np.inf)).sort_values(["subject", "_t", "_n"])
        key = pd.Series(list(zip(s["_t"], s["_n"])), index=s.index)
        dense = key.groupby(s["subject"]).transform(lambda k: pd.factorize(k)[0] + 1)
        df["order"] = dense.reindex(df.index).astype(float)
    return df[SESSION_COLUMNS + [c for c in df.columns if c not in SESSION_COLUMNS]]


def normalise_streams(df: pd.DataFrame) -> pd.DataFrame:
    df = _check(df.copy(), STREAM_COLUMNS, "streams")
    df["subject"] = df["subject"].astype(str)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df


def normalise_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "task" not in df:
        df["task"] = "all"
    df = _check(df, FEATURE_COLUMNS, "features")
    df["subject"] = df["subject"].astype(str)
    df["session"] = df["session"].astype(str)
    df["task"] = df["task"].astype(object).where(df["task"].notna(), "all").astype(str)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df


@dataclass
class Study:
    """Everything known about one study, at every time scale.

    ``maps`` is keyed by ``(modality, task, measure)``, e.g.
    ``("fnirs", "NBack", "hbo_beta/task")`` or ``("eeg", "rest", "imcoh_alpha")``.
    """
    participants: pd.DataFrame = field(default_factory=lambda: empty(PARTICIPANT_COLUMNS))
    sessions: pd.DataFrame = field(default_factory=lambda: empty(SESSION_COLUMNS))
    streams: pd.DataFrame = field(default_factory=lambda: empty(STREAM_COLUMNS))
    features: pd.DataFrame = field(default_factory=lambda: empty(FEATURE_COLUMNS))
    maps: dict[tuple[str, str, str], list[SessionMeasure]] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.sessions):
            self.sessions = normalise_sessions(self.sessions)
        if len(self.streams):
            self.streams = normalise_streams(self.streams)
        if len(self.features):
            self.features = normalise_features(self.features)
        if len(self.participants):
            self.participants = _check(self.participants.copy(), ["subject"], "participants")
            self.participants["subject"] = self.participants["subject"].astype(str)

    # ---- shape --------------------------------------------------------------
    @property
    def subjects(self) -> list[str]:
        s = set(self.sessions["subject"]) | set(self.features["subject"]) | set(self.participants["subject"])
        return sorted(map(str, s))

    def n_sessions(self) -> pd.Series:
        """Distinct sessions per subject."""
        return self.sessions.groupby("subject")["session"].nunique()

    # ---- adding data --------------------------------------------------------
    def add_features(self, df: pd.DataFrame) -> "Study":
        self.features = pd.concat([self.features, normalise_features(df)], ignore_index=True) \
            if len(self.features) else normalise_features(df)
        return self

    def add_streams(self, df: pd.DataFrame) -> "Study":
        self.streams = pd.concat([self.streams, normalise_streams(df)], ignore_index=True) \
            if len(self.streams) else normalise_streams(df)
        return self

    def add_maps(self, modality: str, task: str, measure: str, maps: Iterable[SessionMeasure]) -> "Study":
        self.maps.setdefault((modality, task, measure), []).extend(maps)
        return self

    # ---- views --------------------------------------------------------------
    def wide(self, *, measures: Sequence[str] | None = None, modalities: Sequence[str] | None = None,
             task: str | None = None, with_sessions: bool = True) -> pd.DataFrame:
        """One row per subject x session, one column per ``modality:measure``.

        Session-level features recorded under a task are averaged over tasks
        unless ``task`` selects one. Session columns (phase, order, start) are
        joined so that time and intervention phase are always at hand.
        """
        f = self.features
        if modalities is not None:
            f = f[f.modality.isin(modalities)]
        if measures is not None:
            f = f[f.measure.isin(measures) | (f.modality + ":" + f.measure).isin(measures)]
        if task is not None:
            f = f[(f.task == task) | (f.task == "all")]
        col = f.modality + ":" + f.measure
        W = (f.assign(col=col).pivot_table(index=["subject", "session"], columns="col",
                                            values="value", aggfunc="mean").reset_index())
        W.columns.name = None
        if with_sessions and len(self.sessions):
            s = (self.sessions.drop_duplicates(["subject", "session"])
                 [["subject", "session", "start", "phase", "order"]])
            W = W.merge(s, on=["subject", "session"], how="left")
            W = W.sort_values(["subject", "order"]).reset_index(drop=True)
        return W

    def session_measures(self, modality: str, task: str, measure: str) -> list[SessionMeasure]:
        try:
            return self.maps[(modality, task, measure)]
        except KeyError:
            have = sorted(self.maps)
            raise KeyError(f"no maps for {(modality, task, measure)}; available: {have}") from None

    def summary(self) -> str:
        lines = [f"{len(self.subjects)} subjects, {len(self.sessions.drop_duplicates(['subject', 'session']))} sessions"]
        if len(self.streams):
            for m, g in self.streams.groupby("modality"):
                lines.append(f"  stream {m}: {g.measure.nunique()} measures, {len(g):,} observations")
        if len(self.features):
            for m, g in self.features.groupby("modality"):
                lines.append(f"  features {m}: {g.measure.nunique()} measures")
        for k, v in sorted(self.maps.items()):
            lines.append(f"  maps {k}: {len(v)} sessions")
        return "\n".join(lines)
