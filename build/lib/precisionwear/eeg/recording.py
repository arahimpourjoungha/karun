"""The EEG recording container and the file readers that fill it."""
from __future__ import annotations

import dataclasses
import io
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from ..errors import PrecisionwearError, PrecisionwearWarning
from .montages import Montage, match_montage

EVENT_COLUMNS = ["onset", "code"]


class EEGFormatError(PrecisionwearError, ValueError):
    """A file cannot be read as EEG without guessing something that matters."""


class TimingWarning(PrecisionwearWarning):
    """Timestamps disagree with the declared sampling rate (dropped or late samples)."""


def _empty_events() -> pd.DataFrame:
    return pd.DataFrame({"onset": pd.Series(dtype=float), "code": pd.Series(dtype=object)})


@dataclass
class EEGRecording:
    """One continuous EEG recording.

    Attributes
    ----------
    data : ndarray, shape (n_samples, n_channels)
        Microvolts.
    fs : float
        Sampling rate in Hz. Every filter, band and spectrum depends on it.
    channels : list of str
    montage : Montage, optional
        Side, region and position per channel. Without it, asymmetry and
        linked referencing are unavailable.
    events : DataFrame
        ``onset`` (seconds from the first sample) and ``code``.
    meta : dict
        Anything else the reader found (board, file, accelerometer, ...).
    subject, session, task : str
    start : pandas.Timestamp, optional
        Wall-clock time of the first sample.
    artefact : ndarray of bool, optional
        True where a sample is suspect. Set by preprocessing; artefacts are
        flagged rather than cut so that later stages can skip them without
        splicing discontinuities into the signal (a splice is broadband
        power to any spectral estimator).
    bad_channels : ndarray of bool, optional
        Channels unusable throughout the recording.
    history : tuple of str
        Processing steps applied, in order.
    """
    data: np.ndarray
    fs: float
    channels: list[str]
    montage: Montage | None = None
    events: pd.DataFrame = field(default_factory=_empty_events)
    meta: dict = field(default_factory=dict)
    subject: str = ""
    session: str = ""
    task: str = "all"
    start: pd.Timestamp | None = None
    artefact: np.ndarray | None = None
    bad_channels: np.ndarray | None = None
    history: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        self.data = np.asarray(self.data, dtype=float)
        if self.data.ndim != 2:
            raise ValueError(f"data must be (n_samples, n_channels); got shape {self.data.shape}")
        if not np.isfinite(self.fs) or self.fs <= 0:
            raise ValueError(f"fs must be a positive sampling rate in Hz; got {self.fs}")
        self.fs = float(self.fs)
        self.channels = [str(c) for c in self.channels]
        if len(self.channels) != self.data.shape[1]:
            raise ValueError(f"{len(self.channels)} channel labels for {self.data.shape[1]} data columns")
        if self.montage is not None and list(self.montage.labels) != self.channels:
            raise ValueError("montage labels must match the channel labels in order; use Montage.subset")
        for name, n in (("artefact", self.n_samples), ("bad_channels", self.n_channels)):
            v = getattr(self, name)
            if v is not None:
                v = np.asarray(v, dtype=bool)
                if v.shape != (n,):
                    raise ValueError(f"{name} must have shape ({n},); got {v.shape}")
                setattr(self, name, v)
        self.subject, self.session, self.task = str(self.subject), str(self.session), str(self.task)

    @property
    def n_samples(self) -> int:
        return self.data.shape[0]

    @property
    def n_channels(self) -> int:
        return self.data.shape[1]

    @property
    def duration(self) -> float:
        """Seconds."""
        return self.n_samples / self.fs

    @property
    def clean(self) -> np.ndarray:
        """Boolean per sample, True where not flagged (all True before preprocessing)."""
        return np.ones(self.n_samples, bool) if self.artefact is None else ~self.artefact

    @property
    def good(self) -> np.ndarray:
        """Boolean per channel, True where not flagged bad."""
        return np.ones(self.n_channels, bool) if self.bad_channels is None else ~self.bad_channels

    @property
    def is_preprocessed(self) -> bool:
        return self.artefact is not None

    def replace(self, **changes) -> "EEGRecording":
        return dataclasses.replace(self, **changes)

    def clean_epochs(self, length: float, overlap: float = 0.5) -> np.ndarray:
        """Start samples of the epochs of ``length`` seconds that contain no flagged sample.

        Epochs are on a fixed grid (step ``length * (1 - overlap)``) so that
        the same recording always yields the same epochs.
        """
        n = int(round(length * self.fs))
        if n < 2 or n > self.n_samples:
            return np.empty(0, int)
        step = max(1, int(round(n * (1 - overlap))))
        starts = np.arange(0, self.n_samples - n + 1, step)
        bad = np.concatenate([[0], np.cumsum(~self.clean)])
        return starts[(bad[starts + n] - bad[starts]) == 0]


# ---------------------------------------------------------------------------
# OpenBCI GUI text export
# ---------------------------------------------------------------------------
def read_openbci(path: str | Path, *, montage: str | Montage | None = None, fs: float | None = None,
                 subject: str = "", session: str = "", task: str = "all") -> EEGRecording:
    """Read an OpenBCI GUI raw text export (``OpenBCI-RAW-*.txt``).

    The file is a block of ``%`` header lines (board, number of channels,
    sample rate), optionally a row of column names, then one comma-separated
    row per sample: sample index, the EXG channels in microvolts, accelerometer
    and other auxiliary columns, a Unix timestamp and a formatted timestamp.

    Parameters
    ----------
    montage : str or Montage, optional
        Names the electrodes. The board only knows channel numbers, so without
        it the channels keep generic labels and no left/right information.
    fs : float, optional
        Overrides the header. Required when the header has no sample rate:
        it is never assumed, because boards that differ only in rate write the
        same file shape and a wrong guess rescales every frequency silently.

    Notes
    -----
    Time is rebuilt from ``fs``, never from the sample-index column, which is
    a packet counter that wraps. The Unix timestamps are used for the start
    time and to check for dropped samples: when they imply a rate more than 2%
    away from ``fs``, a :class:`TimingWarning` is raised and the implied rate is
    kept in ``meta['timestamp_fs']``.
    """
    path = Path(path)
    lines = path.read_text().splitlines()
    header = [ln.lstrip("%").strip() for ln in lines if ln.startswith("%")]
    body = [ln for ln in lines if ln.strip() and not ln.startswith("%")]
    if not body:
        raise EEGFormatError(f"{path.name} has a header but no samples")
    info = _parse_header(header)
    rate = fs if fs is not None else info.get("fs")
    if rate is None:
        raise EEGFormatError(f"{path.name}: no sample rate in the header and none given. Pass fs=...; every "
                             "filter and frequency band depends on it.")
    has_names = bool(re.search(r"[A-Za-z]", body[0].split(",")[0]))
    df = pd.read_csv(io.StringIO("\n".join(body)), header=0 if has_names else None, skipinitialspace=True)
    if has_names:
        df.columns = [str(c).strip() for c in df.columns]
        cols = _classify_named(df.columns)
    else:
        n_ch = info.get("n_channels")
        if n_ch is None:
            raise EEGFormatError(f"{path.name}: no column names and no channel count in the header, so the EXG "
                                 "columns cannot be told from the auxiliary ones.")
        cols = _classify_positional(df, n_ch)
    exg = [c for c in cols["exg"] if pd.api.types.is_numeric_dtype(df[c])]
    if not exg:
        raise EEGFormatError(f"{path.name}: no numeric EXG columns found")
    labels = [f"EXG{k}" for k in range(len(exg))]
    mont = match_montage(labels, montage) if montage is not None else None
    meta: dict = {"file": path.name, "board": info.get("board", ""), "format": "openbci-gui"}
    if cols["accel"]:
        meta["accel"] = df[cols["accel"]].to_numpy(float)
    start = None
    if cols["timestamp"] is not None:
        ts = pd.to_numeric(df[cols["timestamp"]], errors="coerce").to_numpy(float)
        start, meta = _check_timestamps(ts, float(rate), meta, path.name)
    events = _marker_events(df[cols["marker"]].to_numpy(float), float(rate)) if cols["marker"] else _empty_events()
    return EEGRecording(df[exg].to_numpy(float), float(rate), list(mont.labels) if mont else labels,
                        montage=mont, events=events, meta=meta, subject=subject, session=session,
                        task=task, start=start)


def _parse_header(header: Sequence[str]) -> dict:
    info: dict = {}
    for h in header:
        low = h.lower()
        num = re.search(r"(\d+(?:\.\d+)?)", h)
        if "sample rate" in low and num:
            info["fs"] = float(num.group(1))
        elif "number of channels" in low and num:
            info["n_channels"] = int(float(num.group(1)))
        elif "board" in low:
            info["board"] = h.split("=", 1)[-1].strip()
    return info


def _classify_named(columns: Sequence[str]) -> dict:
    low = [c.lower() for c in columns]

    def pick(*keys: str) -> list[str]:
        return [c for c, l in zip(columns, low) if any(k in l for k in keys)]

    stamps = [c for c, l in zip(columns, low) if "timestamp" in l and "formatted" not in l]
    markers = pick("marker")
    return {"exg": pick("exg", "eeg"), "accel": pick("accel"),
            "timestamp": stamps[0] if stamps else None, "marker": markers[0] if markers else None}


def _classify_positional(df: pd.DataFrame, n_ch: int) -> dict:
    """Sample index, n EXG, 3 accelerometer, ..., then the timestamp columns."""
    cols = list(df.columns)
    if len(cols) < n_ch + 1:
        raise EEGFormatError(f"header declares {n_ch} channels but rows have only {len(cols)} columns")
    numeric_tail = [c for c in cols[n_ch + 1:] if pd.api.types.is_numeric_dtype(df[c])]
    stamp = next((c for c in reversed(numeric_tail) if np.nanmedian(df[c]) > 1e9), None)
    return {"exg": cols[1:n_ch + 1], "accel": cols[n_ch + 1:n_ch + 4] if len(cols) >= n_ch + 4 else [],
            "timestamp": stamp, "marker": None}


def _check_timestamps(ts: np.ndarray, fs: float, meta: dict, name: str) -> tuple[pd.Timestamp | None, dict]:
    ok = np.isfinite(ts)
    if ok.sum() < 2:
        return None, meta
    start = pd.to_datetime(ts[ok][0], unit="s")
    span = ts[ok][-1] - ts[ok][0]
    if span > 0:
        implied = (ok.sum() - 1) / span
        if abs(implied / fs - 1) > 0.02:
            meta = {**meta, "timestamp_fs": implied}
            warnings.warn(f"{name}: timestamps imply {implied:.1f} Hz but the rate is {fs:g} Hz; samples were "
                          "probably dropped, so event times and durations derived from sample counts are off.",
                          TimingWarning, stacklevel=3)
    return start, meta


def _marker_events(m: np.ndarray, fs: float) -> pd.DataFrame:
    m = np.where(np.isfinite(m), m, 0.0)
    onset = np.flatnonzero((m != 0) & (np.concatenate([[0.0], m[:-1]]) != m))
    return pd.DataFrame({"onset": onset / fs, "code": m[onset]})


# ---------------------------------------------------------------------------
# generic CSV
# ---------------------------------------------------------------------------
def read_eeg_csv(path: str | Path, *, fs: float | None = None, time_column: str | None = None,
                 channels: Sequence[str] | None = None, event_column: str | None = None,
                 montage: str | Montage | None = None, subject: str = "", session: str = "",
                 task: str = "all") -> EEGRecording:
    """Read a CSV with one row per sample and one column per channel (microvolts).

    Parameters
    ----------
    fs : float, optional
        Sampling rate. If omitted, ``time_column`` (seconds) must be given
        and the rate is its median sample spacing.
    channels : sequence of str, optional
        Columns to read as EEG. Default: every numeric column except the time
        and event columns.
    event_column : str, optional
        Column of event codes; a change to a non-zero value is an onset.
    montage : str or Montage, optional
        When the column names are electrode names, the montage is matched by
        name; otherwise by position (counts must agree).
    """
    path = Path(path)
    df = pd.read_csv(path)
    skip = {time_column, event_column} - {None}
    cols = list(channels) if channels is not None else \
        [c for c in df.columns if c not in skip and pd.api.types.is_numeric_dtype(df[c])]
    if not cols:
        raise EEGFormatError(f"{path.name}: no numeric channel columns")
    if fs is None:
        if time_column is None:
            raise EEGFormatError(f"{path.name}: give fs or a time_column; the sampling rate is never assumed")
        dt = np.diff(df[time_column].to_numpy(float))
        if not np.all(dt > 0):
            raise EEGFormatError(f"{path.name}: {time_column!r} is not strictly increasing")
        fs = 1.0 / float(np.median(dt))
    mont = match_montage(cols, montage)
    events = _marker_events(df[event_column].to_numpy(float), fs) if event_column else _empty_events()
    return EEGRecording(df[cols].to_numpy(float), fs, list(mont.labels) if mont else list(cols), montage=mont,
                        events=events, meta={"file": path.name, "format": "csv"}, subject=subject,
                        session=session, task=task)
