"""Reading wristband exports into canonical long streams.

Output is always the :data:`karun.core.STREAM_COLUMNS` table
(subject, timestamp, modality, measure, value), long rather than wide on
purpose: HRV every five minutes, sleep once a night and accelerometry at 32 Hz
do not share a grid, and forcing them onto one would decide a resampling
before anyone has said what each measure is for. :func:`karun.align.align`
reduces each measure by its own rule instead.

Timestamps follow the naive-local policy described in
:mod:`karun.io._common`; pass ``tz`` for devices that log Unix epochs.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .._common import SUBJECT_PATTERN, ReaderWarning, finish_streams, parse_timestamps, subject_from_path
from .mapping import ColumnEntry, ColumnMapping, propose_mapping
from .presets import BrandPreset, get_preset

MODALITY = "wristband"


def read_wristband(path: str | Path, preset: str | BrandPreset = "generic_wide", *,
                   mapping: ColumnMapping | None = None, subject: str | None = None, tz: str | None = None,
                   pattern: str = "*.csv", subject_pattern: str = SUBJECT_PATTERN,
                   dayfirst: bool | None = None, preset_directory: str | Path | None = None) -> pd.DataFrame:
    """Read a wristband export (file or folder) into long streams.

    Parameters
    ----------
    path
        A CSV file; a folder of CSVs (read recursively and stacked); or, for
        the ``e4`` layout, a recording folder of per-signal files (or a folder
        of such folders).
    preset
        Preset id or object (see :func:`preset_table`). Check its ``verified``
        flag: of the built-ins only ``webe`` has been checked against a real export.
    mapping
        A mapping from :func:`propose_mapping`, corrected or not. When given it
        replaces the guess for every file read.
    subject
        Subject id; wins over a subject column and over the path. Without
        either, the id is taken from the nearest folder or file name matching
        ``subject_pattern`` (default
        :data:`~karun.io._common.SUBJECT_PATTERN`).
    tz
        The participant's IANA zone, used for epoch times and offset-aware
        text (see the module notes).
    dayfirst
        Force the reading of slash dates; inferred per column by default.

    Raises
    ------
    ValueError
        No timestamp column is mapped, nothing is mapped to a measure, or no
        subject id can be found.
    """
    path = Path(path)
    p = get_preset(preset, preset_directory)
    if p.layout == "e4":
        folders = sorted({f.parent for f in path.rglob("*.csv")}) if path.is_dir() else []
        if not folders:
            raise FileNotFoundError(f"no per-signal CSV files under {path}")
        frames = [_read_e4(f, p, mapping, _subject(subject, None, f / "x.csv", subject_pattern, path.parent), tz)
                  for f in folders]
        return finish_streams(frames, str(path))
    if path.is_dir():
        files = sorted(f for f in path.rglob(pattern) if f.is_file() and not f.name.startswith((".", "~$")))
        if not files:
            raise FileNotFoundError(f"no {pattern} files under {path}")
        frames = []
        for f in files:
            try:
                frames.append(_read_table(f, p, mapping, subject, tz, dayfirst, subject_pattern, path))
            except ValueError as e:
                warnings.warn(f"skipped {f.name}: {e}", ReaderWarning, stacklevel=2)
        return finish_streams(frames, str(path))
    if not path.is_file():
        raise FileNotFoundError(f"not a file or folder: {path}")
    return finish_streams([_read_table(path, p, mapping, subject, tz, dayfirst, subject_pattern)], str(path))


def _read_table(path: Path, p: BrandPreset, mapping: ColumnMapping | None, subject: str | None,
                tz: str | None, dayfirst: bool | None, subject_pattern: str,
                root: Path | None = None) -> pd.DataFrame:
    df = pd.read_csv(path, skiprows=p.skip_rows, low_memory=False)
    m = mapping if mapping is not None else propose_mapping(df, p)
    time_col = m.column("time")
    if time_col is None or time_col not in df:
        raise ValueError(f"no timestamp column mapped in {path.name}; mark one with mapping.set(<column>, "
                         "role='time'). A reading that cannot be placed in time cannot be aligned.")
    if p.untimed_rows_expected:
        df = df[df[time_col].notna() & (df[time_col].astype(str).str.strip() != "")].reset_index(drop=True)
    for col in p.zero_is_missing:
        if col in df:
            v = pd.to_numeric(df[col], errors="coerce")
            df[col] = v.mask(v == 0)
    ts = parse_timestamps(df[time_col], tz=tz, dayfirst=dayfirst, label=f"{path.name}:{time_col}")
    sub_col = m.column("subject")
    subj = _subject(subject, df[sub_col] if sub_col in df else None, path, subject_pattern, root)

    if m.layout == "long":
        return _long_rows(df, m, ts, subj, path)
    entries = [e for e in m.measures() if e.source in df]
    if not entries:
        raise ValueError(f"nothing in {path.name} is mapped to a measure; columns: {list(df.columns)}")
    return pd.concat([_rows(subj, ts, e.measure, pd.to_numeric(df[e.source], errors="coerce") * e.scale)
                      for e in entries], ignore_index=True)


def _long_rows(df: pd.DataFrame, m: ColumnMapping, ts: pd.Series, subj: str | pd.Series, path: Path) -> pd.DataFrame:
    label_col, value_col = m.column("label"), m.column("value")
    if label_col not in df or value_col not in df:
        raise ValueError(f"long layout needs a label and a value column in {path.name}; "
                         f"have label={label_col!r}, value={value_col!r}")
    lut = {e.source: e for e in m.measures()}
    labels = df[label_col].astype(str)
    unmapped = sorted(set(labels.unique()) - set(lut))
    if unmapped:
        warnings.warn(f"{path.name}: labels {unmapped} are not mapped to a measure and were not imported.",
                      ReaderWarning, stacklevel=4)
    keep = labels.isin(lut).to_numpy()
    measure = labels[keep].map(lambda x: lut[x].measure).to_numpy()
    scale = labels[keep].map(lambda x: lut[x].scale).to_numpy(float)
    value = pd.to_numeric(df[value_col], errors="coerce").to_numpy(float)[keep] * scale
    subj = subj.to_numpy()[keep] if isinstance(subj, pd.Series) else subj
    return pd.DataFrame({"subject": subj, "timestamp": ts.to_numpy()[keep], "modality": MODALITY,
                         "measure": measure, "value": value})


def _read_e4(folder: Path, p: BrandPreset, mapping: ColumnMapping | None, subj: str,
             tz: str | None) -> pd.DataFrame:
    entries: list[ColumnEntry] = mapping.measures() if mapping is not None else propose_mapping(folder, p).measures()
    frames = []
    for e in entries:
        f = folder / f"{e.source}.csv"
        if not f.is_file():
            continue
        raw = pd.read_csv(f, header=None).apply(pd.to_numeric, errors="coerce").to_numpy(float)
        if raw.shape[0] < 3 or not np.isfinite(raw[0, 0]):
            continue
        t0 = raw[0, 0]
        if e.source.upper() == "IBI":
            # (seconds since start, interval in seconds); the beat is stamped where it ends
            offset, values = raw[1:, 0], raw[1:, 1]
        else:
            fs = raw[1, 0]
            if not np.isfinite(fs) or fs <= 0:
                continue
            samples = raw[2:]
            values = np.sqrt(np.nansum(samples ** 2, axis=1)) if samples.shape[1] > 1 else samples[:, 0]
            offset = np.arange(len(values)) / fs
        ts = parse_timestamps(pd.Series(t0 + offset), tz=tz, label=f"{folder.name}/{f.name}")
        frames.append(_rows(subj, ts, e.measure, pd.Series(values * e.scale)))
    if not frames:
        raise ValueError(f"no readable signal files in {folder}")
    return pd.concat(frames, ignore_index=True)


def _rows(subj: str | pd.Series, ts: pd.Series, measure: str, value: pd.Series) -> pd.DataFrame:
    subj = subj.to_numpy() if isinstance(subj, pd.Series) else subj
    return pd.DataFrame({"subject": subj, "timestamp": ts.to_numpy(), "modality": MODALITY,
                         "measure": measure, "value": value.to_numpy(float)})


def _subject(explicit: str | None, column: pd.Series | None, path: Path, pattern: str,
             root: Path | None = None) -> str | pd.Series:
    """One id for the whole file, or a per-row column."""
    if explicit is not None:
        return str(explicit)
    if column is not None:
        return column.astype(str).str.strip()
    found = subject_from_path(path, pattern, root)
    if found is None:
        raise ValueError(f"no subject id for {path}: no subject column, nothing in the path matches "
                         f"{pattern!r}; pass subject=")
    return found


def rmssd_from_ibi(streams: pd.DataFrame, window: str = "5min", *, min_intervals: int = 10,
                   max_gap_factor: float = 1.5) -> pd.DataFrame:
    """HRV (RMSSD, ms) over consecutive windows, from an ``IBI`` stream.

    Successive differences are taken only between beats that really are
    successive: wrist devices drop beats they cannot resolve, and the
    difference across a gap is not a beat-to-beat change. A pair counts when
    the time between the two beats is within ``max_gap_factor`` of the later
    interval. Windows with fewer than ``min_intervals`` valid differences are
    dropped rather than reported from a handful of beats.

    Returns
    -------
    DataFrame
        Long streams with measure ``HRV_RMSSD`` stamped at the window start.
    """
    ibi = streams[streams["measure"] == "IBI"].sort_values(["subject", "timestamp"])
    out = []
    for subj, g in ibi.groupby("subject", sort=True):
        t = g["timestamp"].astype("datetime64[ns]").to_numpy()
        v = g["value"].to_numpy(float)
        gap = np.diff(t).astype("timedelta64[ns]").astype(float) / 1e6
        ok = gap <= max_gap_factor * v[1:]
        d = pd.DataFrame({"t": t[1:][ok], "sq": np.diff(v)[ok] ** 2})
        if d.empty:
            continue
        agg = d.groupby(d["t"].dt.floor(window))["sq"].agg(["mean", "size"])
        agg = agg[agg["size"] >= min_intervals]
        out.append(pd.DataFrame({"subject": subj, "timestamp": agg.index.to_numpy(),
                                 "modality": g["modality"].iloc[0], "measure": "HRV_RMSSD",
                                 "value": np.sqrt(agg["mean"].to_numpy())}))
    return finish_streams(out, "rmssd_from_ibi")
