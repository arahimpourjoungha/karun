"""Brain Games tablet recordings of a simulated session, readable by :func:`wnirs.io.read_brain_games`.

The forward model runs the other way from the preprocessing pipeline: the
planted haemodynamic response (the session's ``hbo_beta/task`` map times an
HRF-convolved task regressor), a systemic oscillation shared by all channels
and carried alone by the short channels, and AR(1) noise are turned into
optical density with the modified Beer-Lambert law and then into detector
voltages above the dark level. The file carries every montage channel at both
wavelengths and both LED levels, a few never-illuminated pairs that read the
dark level, and per-detector DC columns.
"""
from __future__ import annotations

from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import lfilter
from wnirs.preproc import dpf, extinction

APP_WORD = {"Flanker": "Fish", "NBack": "NBack", "GoNogo": "SkipX", "Rest": "Rest"}
FS = 7.05
DARK = np.array([1.511, 1.507])
CEILING = 4.99
WAVELENGTHS = (750.0, 860.0)
LED_RP, LED_LP = (100, 69), (20, 20)
UNUSED_PAIRS = [(8, d) for d in range(10, 17)]
N_DETECTORS = 16


def headband_layout() -> pd.DataFrame:
    with resources.as_file(resources.files("wnirs") / "data" / "wnirs_layout_full.csv") as f:
        return pd.read_csv(f)


def recording_name(task: str, kind: str, session: str, subject: str, when: pd.Timestamp) -> str:
    return f"{APP_WORD[task]}_{kind}_Session{session}_{subject}_{when:%Y%m%d_%H%M%S}"


def hrf(fs: float, length: float = 32.0) -> np.ndarray:
    """Double-gamma haemodynamic response, peak near 5 s, unit maximum."""
    t = np.arange(0.0, length, 1.0 / fs)
    h = stats.gamma.pdf(t, 6) - stats.gamma.pdf(t, 16) / 6
    return h / h.max()


def task_regressor(time: np.ndarray, trials: pd.DataFrame) -> np.ndarray:
    """Trial boxcars convolved with the HRF, scaled to unit peak (zero without trials).

    A map value ``beta`` therefore means a response peaking at ``beta`` uM.
    """
    drive = np.zeros(time.size)
    for on, du in zip(trials.get("onset", []), trials.get("duration", [])):
        drive[(time >= on) & (time < on + du)] = 1.0
    if not drive.any():
        return drive
    fs = 1.0 / np.median(np.diff(time))
    r = np.convolve(drive, hrf(fs))[:time.size]
    return r / r.max()


def _od(hbo: np.ndarray, hbr: np.ndarray, sd_mm: float = 30.0, age: float = 28.0) -> np.ndarray:
    lam = np.asarray(WAVELENGTHS)
    E = extinction(lam) * ((sd_mm / 10.0) * dpf(age, lam))[:, None]
    return np.stack([hbo, hbr], axis=-1) * 1e-6 @ E.T


def write_recording(folder: Path, *, subject: str, session: str, task: str, start: pd.Timestamp,
                    beta: np.ndarray | None, trials: pd.DataFrame, duration: float,
                    rng: np.random.Generator) -> tuple[Path, Path | None]:
    """Write one SensorData CSV (and its BehavioralData workbook when there are trials).

    Parameters
    ----------
    beta : (n_long,) array or None
        Peak HbO response per long channel, in layout order of the long
        channels; ``None`` (rest) gives no evoked response.
    trials : DataFrame
        onset, duration, condition, rt, correct (empty for rest).
    """
    if task not in APP_WORD:
        raise ValueError(f"{task!r} is not a Brain Games paradigm ({sorted(APP_WORD)})")
    folder.mkdir(parents=True, exist_ok=True)
    layout = headband_layout()
    is_long = layout["Type"].to_numpy() == 1
    C = len(layout)
    n = int(round(duration * FS))
    time = np.round(0.14 + np.arange(n) / FS + rng.uniform(-0.002, 0.002, n), 5)

    gain = np.zeros(C)
    if beta is not None:
        gain[is_long] = beta
    evoked = np.outer(task_regressor(time, trials), gain)
    systemic = (0.5 * np.sin(2 * np.pi * 0.09 * time + rng.uniform(0, 2 * np.pi))
                + 0.3 * np.sin(2 * np.pi * 0.03 * time + rng.uniform(0, 2 * np.pi)))
    share = rng.uniform(0.7, 1.3, C)
    noise = lfilter([1.0], [1.0, -0.7], rng.standard_normal((n, C, 2)), axis=0) * 0.05
    hbo = evoked + np.outer(systemic, share) + noise[..., 0]
    hbr = -0.3 * evoked - 0.25 * np.outer(systemic, share) + 0.6 * noise[..., 1]
    od = _od(hbo, hbr) + 0.003 * np.sin(2 * np.pi * 1.1 * time)[:, None, None]

    light = np.where(is_long[:, None], rng.uniform(0.3, 0.9, (C, 2)), rng.uniform(2.0, 2.8, (C, 2)))
    signal = light * 10.0 ** (-od)
    rp = np.minimum(DARK + signal + 0.0006 * rng.standard_normal((n, C, 2)), CEILING)
    lp = DARK + 0.05 * signal + 0.0006 * rng.standard_normal((n, C, 2))
    unused = DARK + 0.002 * rng.random((1, len(UNUSED_PAIRS), 1)) \
        + 0.0006 * rng.standard_normal((n, len(UNUSED_PAIRS), 2))
    dc = DARK[0] + 0.01 * rng.random(N_DETECTORS) + 0.0005 * rng.standard_normal((n, N_DETECTORS))

    pairs = list(zip(layout["S"], layout["D"])) + UNUSED_PAIRS
    rp_all = np.concatenate([rp, unused], axis=1)
    lp_all = np.concatenate([lp, unused], axis=1)
    header, cols = ["Time", "Stimulus"], [time[:, None], np.zeros((n, 1))]
    for k, (s, d) in enumerate(pairs):
        header += [f" S{s}-D{d}-740nm-RP", f" S{s}-D{d}-850nm-RP", "ledPowerLevel-740nm-RP",
                   " ledPowerLevel-850nm-RP", f" S{s}-D{d}-740nm-LP", f" S{s}-D{d}-850nm-LP",
                   " ledPowerLevel-740nm-LP", " ledPowerLevel-850nm-LP"]
        cols += [rp_all[:, k], np.tile(LED_RP, (n, 1)), lp_all[:, k], np.tile(LED_LP, (n, 1))]
    header += [f"D{d}-DC" for d in range(1, N_DETECTORS + 1)]
    cols.append(dc)
    table = np.column_stack(cols).astype(np.float32)

    sensor = folder / (recording_name(task, "SensorData", session, subject, start) + ".csv")
    np.savetxt(sensor, table, delimiter=",", fmt="%.7g", header=",".join(header), comments="")

    beh = None
    if len(trials):
        beh = folder / (recording_name(task, "BehavioralData", session, subject,
                                       start + pd.Timedelta(seconds=duration + 25)) + ".xlsx")
        behaviour_workbook(task, trials, start).to_excel(beh, sheet_name="TEST", index=False)
    return sensor, beh


def behaviour_workbook(task: str, trials: pd.DataFrame, start: pd.Timestamp) -> pd.DataFrame:
    """The tablet's TEST sheet: onsets in seconds on the sensor clock, condition in the task's own column."""
    rt = trials["rt"].to_numpy(float)
    correct = trials["correct"].to_numpy(bool)
    responded = rt > 0
    cond = trials["condition"].astype(str).to_numpy()
    sheet = pd.DataFrame({
        "stimOnTime": [(start + pd.Timedelta(seconds=float(t))).strftime("%m/%d/%Y %H:%M:%S")
                       for t in trials["onset"]],
        "stimOn_ms": trials["onset"].to_numpy(float),
        "stimOffTime": np.round(trials["onset"] + trials["duration"], 3).to_numpy(float),
        "accuracy": correct.astype(int), "omission": (~responded).astype(int),
        "responseTime": np.where(responded, rt, 0.0),
        "commissionError": (responded & ~correct).astype(int)})
    if task == "NBack":
        sheet.insert(0, "block", cond)
        sheet.insert(0, "stimuliPresented", [str(d) for d in (np.arange(len(cond)) % 9 + 1)])
    elif task == "Flanker":
        sheet.insert(0, "stimuliType", cond)
        sheet.insert(0, "stimuliPresented", np.where(cond == "congruent", "22222", "11211"))
    elif task == "GoNogo":
        sheet.insert(0, "stimuliPresented", np.where(cond == "NoGo", "X", "A"))
    return sheet
