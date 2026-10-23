"""Raw files in the formats devices and survey tools export.

Layout under the output folder::

    participants.csv                         subject, group
    <subject>/ema/<subject>_ema_export.csv   REDCap-style export, one per subject
                                             (or ema/ema_export.csv for the whole study)
    <subject>/wristband/heart_rate.csv       dateTime, bpm             (one row per worn minute)
    <subject>/wristband/steps.csv            dateTime, steps           (every minute)
    <subject>/wristband/sleep.csv            dateOfSleep, endTime, minutesAsleep, timeInBed, efficiency
    <subject>/wristband/hrv.csv              timestamp, rmssd          (stamped at wake)
    <subject>/eeg/OpenBCI-RAW-<YYYY-MM-DD_HH-MM-SS>.txt
    <subject>/Tablet_backup/<App>_SensorData_Session<N>_<subject>_<YYYYMMDD_HHMMSS>.csv (+ BehavioralData .xlsx)
    simulation_manifest.csv                  what was written (subject, session, task, modality, kind, path)

Minute timestamps are written ``M/D/YYYY h:mm:ss AM/PM`` (no leading zeros,
12-hour clock), sleep and HRV stamps ISO 8601 -- one export, two clock
formats, as vendor exports mix them. Minutes off the wrist have no
heart-rate row and zero steps; nights off the wrist have no sleep or HRV row.
Sleep efficiency is in percent. Columns follow the Fitbit-style preset of
:func:`precisionwear.io.read_wristband`.

The EMA export has one row per prompt: ``record_id``, ``redcap_event_name``
(``day_<n>_arm_1``), ``redcap_repeat_instrument`` (``ema``),
``redcap_repeat_instance``, ``sent_date``/``sent_time`` (when sent),
``ema_date``/``ema_time`` (when answered, blank if not), one column per item
and ``ema_complete`` (2 answered, 0 not). Missing item responses -- an
unanswered prompt or a skipped item -- are coded ``99``. Dates use a
different format per subject (``GroundTruth.subjects.ema_date_format``),
cycling through ``EMAConfig.date_formats`` (ISO, ``MM/DD/YYYY``,
``DD.MM.YYYY`` by default), as exports from differently configured devices
do; times are ``HH:MM``. Subjects whose dates never pass day 12 are
ambiguous in the slash and dot formats, exactly as real exports are.

EEG files follow the OpenBCI GUI text export (8-channel Cyton, 250 Hz,
``%`` header lines, then ``Sample Index, EXG Channel 0..7, Accel Channel 0..2,
Timestamp, Timestamp (Formatted)``), in microvolts. Each channel is a sum of
band-limited noise whose power in each band is ``10 ** <band>_log_abs`` of the
session's observed map, so band power estimated from the file tracks the map
(up to filter leakage); the channel order is ``BrainConfig.eeg_channels``.
Connectivity maps are not encoded in the raw EEG or fNIRS time series.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from ..eeg.sessions import power_map_name
from .behaviour import recording_length
from .design import child_rng
from .fnirs_raw import APP_WORD, write_recording
from .study import FNIRS_ACTIVATION

if TYPE_CHECKING:
    from .study import SimulatedStudy

EEG_FS = 250.0
BAND_EDGES = {"delta": (1.0, 4.0), "theta": (4.0, 8.0), "alpha": (8.0, 13.0), "beta": (13.0, 30.0),
              "gamma": (30.0, 45.0)}
_LEADING_ZERO = re.compile(r"(^|/| )0(\d)")


def us_clock(ts: pd.Series) -> pd.Series:
    """``1/5/2026 9:07:00 AM``: month/day/year without padding, 12-hour clock."""
    return ts.dt.strftime("%m/%d/%Y %I:%M:%S %p").str.replace(_LEADING_ZERO, r"\1\2", regex=True)


def write_wristband(folder: Path, data) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    m, n = data.minutes, data.nights
    hr = m.dropna(subset=["hr"])
    files = {
        "heart_rate.csv": pd.DataFrame({"dateTime": us_clock(hr["timestamp"]), "bpm": hr["hr"].astype(int)}),
        "steps.csv": pd.DataFrame({"dateTime": us_clock(m["timestamp"]), "steps": m["steps"].astype(int)}),
        "sleep.csv": pd.DataFrame({"dateOfSleep": n["date"].dt.strftime("%Y-%m-%d"),
                                   "endTime": n["wake"].dt.strftime("%Y-%m-%dT%H:%M:%S.000"),
                                   "minutesAsleep": n["minutes_asleep"].astype(int),
                                   "timeInBed": n["time_in_bed"].astype(int),
                                   "efficiency": n["efficiency"].astype(int)}),
        "hrv.csv": pd.DataFrame({"timestamp": n["wake"].dt.strftime("%Y-%m-%dT%H:%M:%S"), "rmssd": n["rmssd"]}),
    }
    out = []
    for name, df in files.items():
        df.to_csv(folder / name, index=False)
        out.append(folder / name)
    return out


def write_ema(path: Path, prompts: pd.DataFrame, items: list[str], formats: dict[str, str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    p = prompts.sort_values(["subject", "prompt"]).reset_index(drop=True)
    fmt = p["subject"].map(formats)

    def date(ts: pd.Series) -> pd.Series:
        return pd.Series([t.strftime(f) if pd.notna(t) else "" for t, f in zip(ts, fmt)], index=ts.index)

    df = pd.DataFrame({"record_id": p["subject"], "redcap_event_name": "day_" + (p["day"] + 1).astype(str) + "_arm_1",
                       "redcap_repeat_instrument": "ema",
                       "redcap_repeat_instance": p.groupby(["subject", "day"]).cumcount() + 1,
                       "sent_date": date(p["prompt"]), "sent_time": p["prompt"].dt.strftime("%H:%M"),
                       "ema_date": date(p["response"]),
                       "ema_time": p["response"].dt.strftime("%H:%M").fillna("")})
    for it in items:
        df[it] = p[it].fillna(99).astype(int)
    df["ema_complete"] = np.where(p["answered"], 2, 0)
    df.to_csv(path, index=False)
    return path


def eeg_signal(powers: dict[str, np.ndarray], seconds: float, rng: np.random.Generator) -> np.ndarray:
    """``(samples, channels)`` microvolts with ``10 ** power`` uV^2 of variance in each band."""
    n = int(round(seconds * EEG_FS))
    C = len(next(iter(powers.values())))
    x = 0.5 * rng.standard_normal((n, C))
    for band, p in powers.items():
        lo, hi = BAND_EDGES[band]
        sos = butter(4, [lo, hi], btype="band", fs=EEG_FS, output="sos")
        comp = sosfiltfilt(sos, rng.standard_normal((n, C)), axis=0)
        x += comp / comp.std(axis=0) * np.sqrt(10.0 ** np.asarray(p))
    return x


def write_openbci(path: Path, signal: np.ndarray, start: pd.Timestamp, rng: np.random.Generator) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    n, C = signal.shape
    t = start + pd.to_timedelta(np.arange(n) / EEG_FS, unit="s")
    unix = (t - pd.Timestamp("1970-01-01")).total_seconds().to_numpy()
    accel = np.zeros((n, 3))
    accel[::25] = np.round(rng.normal([0.0, 0.0, 1.0], 0.01, (len(range(0, n, 25)), 3)), 3)
    body = pd.DataFrame(np.column_stack([np.arange(n) % 256, np.round(signal, 4), accel]),
                        columns=["Sample Index"] + [f" EXG Channel {c}" for c in range(C)]
                        + [f" Accel Channel {a}" for a in range(3)])
    body["Sample Index"] = body["Sample Index"].astype(int)
    body[" Timestamp"] = np.round(unix, 3)
    body[" Timestamp (Formatted)"] = [" " + s[:-3] for s in t.strftime("%Y-%m-%d %H:%M:%S.%f")]
    with open(path, "w") as f:
        f.write("%OpenBCI Raw EXG Data\n")
        f.write(f"%Number of channels = {C}\n")
        f.write(f"%Sample Rate = {EEG_FS:.0f} Hz\n")
        f.write("%Board = OpenBCI_GUI$BoardCytonSerial\n")
        body.to_csv(f, index=False)
    return path


def write_study(sim: "SimulatedStudy", root: Path, *, modalities: tuple[str, ...],
                subjects: list[str] | None, sessions: list[str] | None, eeg_seconds: float,
                ema_per_subject: bool = True) -> pd.DataFrame:
    unknown = set(modalities) - {"wristband", "ema", "fnirs", "eeg"}
    if unknown:
        raise ValueError(f"unknown modalities {sorted(unknown)}")
    truth, study = sim.truth, sim.study
    cfg = truth.config
    root.mkdir(parents=True, exist_ok=True)
    keep = subjects or list(truth.subjects["subject"])
    rows = []

    def add(subject, session, task, modality, kind, path):
        rows.append({"subject": subject, "session": session, "task": task, "modality": modality,
                     "kind": kind, "path": str(path)})

    study.participants[study.participants["subject"].isin(keep)].to_csv(root / "participants.csv", index=False)
    add("", "", "", "", "participants", root / "participants.csv")
    if "wristband" in modalities:
        for s in keep:
            for p in write_wristband(root / s / "wristband", sim.wristband[s]):
                add(s, "", "", "wristband", p.stem, p)
    if "ema" in modalities:
        formats = dict(zip(truth.subjects["subject"], truth.subjects["ema_date_format"]))
        prompts = truth.ema_prompts[truth.ema_prompts["subject"].isin(keep)]
        items = list(truth.ema_items["item"])
        if ema_per_subject:
            for sid, g in prompts.groupby("subject"):
                add(sid, "", "", "ema", "redcap_export",
                    write_ema(root / sid / "ema" / f"{sid}_ema_export.csv", g, items, formats))
        else:
            add("", "", "", "ema", "redcap_export", write_ema(root / "ema" / "ema_export.csv", prompts, items, formats))

    ses = study.sessions[study.sessions["subject"].isin(keep)]
    if sessions is not None:
        ses = ses[ses["session"].isin(sessions)]
    trials = sim.trials
    if "fnirs" in modalities and cfg.brain.fnirs:
        for r in ses[ses["task"].isin(list(APP_WORD))].itertuples():
            key = ("fnirs", r.task, FNIRS_ACTIVATION)
            beta = None
            if key in study.maps:
                beta = next(m.measure for m in study.maps[key] if m.subject == r.subject and m.session == r.session)
            tr = trials[(trials["subject"] == r.subject) & (trials["session"] == r.session)
                        & (trials["task"] == r.task)] if len(trials) else pd.DataFrame()
            sensor, beh = write_recording(root / r.subject / "Tablet_backup", subject=r.subject, session=r.session,
                                          task=r.task, start=r.start, beta=beta, trials=tr,
                                          duration=recording_length(tr) if len(tr) else 120.0,
                                          rng=child_rng(cfg.seed, "raw_fnirs", r.subject, r.session, r.task))
            add(r.subject, r.session, r.task, "fnirs", "sensor", sensor)
            if beh is not None:
                add(r.subject, r.session, r.task, "fnirs", "behaviour", beh)
    if "eeg" in modalities and cfg.brain.eeg:
        bands = [b for b in cfg.brain.eeg_bands if b in BAND_EDGES]
        lookup = {b: {} for b in bands}
        for b in bands:
            for t in cfg.design.tasks:
                for m in study.maps.get(("eeg", t, power_map_name(b)), []):
                    lookup[b][(m.subject, m.session, m.task)] = m.measure
        for r in ses.itertuples():
            powers = {b: lookup[b][(r.subject, r.session, r.task)] for b in bands
                      if (r.subject, r.session, r.task) in lookup[b]}
            if not powers:
                continue
            rng = child_rng(cfg.seed, "raw_eeg", r.subject, r.session, r.task)
            path = root / r.subject / "eeg" / f"OpenBCI-RAW-{r.start:%Y-%m-%d_%H-%M-%S}.txt"
            write_openbci(path, eeg_signal(powers, eeg_seconds, rng), r.start, rng)
            add(r.subject, r.session, r.task, "eeg", "openbci", path)
    manifest = pd.DataFrame(rows)
    manifest.to_csv(root / "simulation_manifest.csv", index=False)
    return manifest
