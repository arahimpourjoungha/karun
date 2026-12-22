"""Wristband streams generated from the latent states."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from .config import WristbandConfig
from .states import Intraday

MINUTES = 1440


@dataclass
class WristbandData:
    """One subject's wristband output, in the shapes the raw exports need.

    ``minutes``  timestamp, hr (NaN while not worn), steps (0 while not worn)
    ``nights``   date (the morning the night ends), bed_start, wake, minutes_asleep,
                 time_in_bed, efficiency (percent), rmssd -- nights not worn are absent
    ``nonwear``  start, end of every non-wear interval
    ``params``   the subject's drawn parameters
    """
    minutes: pd.DataFrame
    nights: pd.DataFrame
    nonwear: pd.DataFrame
    params: dict[str, float]


def simulate_wristband(cfg: WristbandConfig, enrolled: pd.Timestamp, z: np.ndarray, states: tuple[str, ...],
                       minute_days: np.ndarray, rng: np.random.Generator,
                       intraday: Intraday | None = None) -> WristbandData:
    """Simulate one subject.

    Sleep on the night ending on day ``d`` depends on day ``d - 1``'s state
    (a lag of one day); heart rate, steps and RMSSD on the same day's state.
    With ``intraday``, minute heart rate and step bouts follow the state at
    that minute (the day's state plus the within-day deviation).
    """
    n_days = z.shape[0]
    zs = {k: z[:, states.index(k)] if k in states else np.zeros(n_days) for k in ("stress", "energy", "sleep_need")}
    params = {"hr_base": cfg.hr_base + cfg.hr_base_sd * rng.standard_normal(),
              "hr_stress": cfg.hr_stress + cfg.hr_stress_sd * rng.standard_normal(),
              "sleep_minutes": cfg.sleep_minutes + cfg.sleep_minutes_sd * rng.standard_normal(),
              "log_rmssd": np.log(cfg.rmssd) + cfg.rmssd_log_sd * rng.standard_normal()}

    # nights 0..n_days (one more than days, so the evening of the last day has a bedtime)
    prev = np.r_[0, np.arange(n_days)]                      # the day whose state drives night d
    asleep = np.clip(params["sleep_minutes"] + cfg.sleep_need * zs["sleep_need"][prev]
                     + cfg.sleep_stress * zs["stress"][prev]
                     + cfg.sleep_noise_sd * rng.standard_normal(n_days + 1), 180, 720)
    eff = np.clip(cfg.efficiency + cfg.efficiency_stress * zs["stress"][prev]
                  + cfg.efficiency_noise_sd * rng.standard_normal(n_days + 1), 0.6, 0.99)
    in_bed = asleep / eff
    onset = -60.0 + 30.0 * rng.standard_normal(n_days + 1)          # minutes from midnight of day d
    wake = onset + in_bed
    rmssd = np.exp(params["log_rmssd"] + cfg.rmssd_stress * zs["stress"][prev]
                   + cfg.rmssd_noise_sd * rng.standard_normal(n_days + 1))

    off_day = rng.random(n_days) < cfg.nonwear_day_prob
    gap_on = (rng.random(n_days) < cfg.nonwear_prob) & ~off_day
    gap_len = rng.integers(cfg.nonwear_minutes[0], cfg.nonwear_minutes[1] + 1, n_days)
    lo = np.clip(wake[:n_days], 0, MINUTES)
    hi = np.maximum(lo + 1, np.minimum(MINUTES, MINUTES + onset[1:]) - gap_len)   # gap ends by bedtime and midnight
    gap_start = np.floor(lo + rng.random(n_days) * (hi - lo)).astype(int)

    day0 = enrolled.normalize()
    dates = day0 + pd.to_timedelta(np.arange(n_days + 1), unit="D")
    nights = pd.DataFrame({
        "date": dates, "bed_start": dates + pd.to_timedelta(np.round(onset), unit="min"),
        "wake": dates + pd.to_timedelta(np.round(wake), unit="min"),
        "minutes_asleep": np.round(asleep), "time_in_bed": np.round(in_bed),
        "efficiency": np.round(100 * np.round(asleep) / np.round(in_bed)), "rmssd": np.round(rmssd, 1)})
    # night 0 precedes the first study day; a night is lost when its morning's day is off the wrist
    nights = nights.iloc[1:n_days][~off_day[1:]].reset_index(drop=True)

    nonwear = [(dates[d], dates[d] + pd.Timedelta(days=1)) for d in np.flatnonzero(off_day)]
    nonwear += [(dates[d] + pd.Timedelta(minutes=int(gap_start[d])),
                 dates[d] + pd.Timedelta(minutes=int(gap_start[d] + gap_len[d])))
                for d in np.flatnonzero(gap_on)]
    nonwear = pd.DataFrame(sorted(nonwear), columns=["start", "end"])

    frames = [_minute_day(cfg, params, d, dates[d], _minute_states(zs, d, states, intraday), onset, wake,
                          off_day[d], gap_start[d] if gap_on[d] else None, gap_len[d], rng)
              for d in np.asarray(minute_days, int) if 0 <= d < n_days]
    minutes = (pd.concat(frames, ignore_index=True) if frames
               else pd.DataFrame({"timestamp": pd.Series(dtype="datetime64[ns]"), "hr": [], "steps": []}))
    return WristbandData(minutes, nights, nonwear, params)


def _minute_states(zs: dict, d: int, states: tuple[str, ...], intraday: Intraday | None) -> dict:
    """Stress and energy at every minute of day ``d``."""
    m = np.arange(MINUTES)
    out = {}
    for k in ("stress", "energy"):
        v = np.full(MINUTES, zs[k][d])
        if intraday is not None and k in states:
            v = v + intraday.at(d, m)[:, states.index(k)]
        out[k] = v
    return out


def _minute_day(cfg: WristbandConfig, params: dict, d: int, date: pd.Timestamp, zs: dict, onset: np.ndarray,
                wake: np.ndarray, off: bool, gap_start: int | None, gap_len: int,
                rng: np.random.Generator) -> pd.DataFrame:
    m = np.arange(MINUTES)
    in_bed = ((m >= onset[d]) & (m < wake[d])) | (m >= MINUTES + onset[d + 1])
    awake = ~in_bed

    p_start = cfg.bout_rate / 60.0 * np.exp(cfg.bout_energy * zs["energy"])
    starts = np.flatnonzero(awake & (rng.random(MINUTES) < p_start))
    lengths = rng.geometric(1.0 / cfg.bout_minutes, starts.size)
    cadence = np.clip(cfg.cadence + 15.0 * rng.standard_normal(starts.size), 40, 160)
    steps = np.zeros(MINUTES)
    for s, n, c in zip(starts, lengths, cadence):
        steps[s:s + n] = np.maximum(steps[s:s + n], c + 8.0 * rng.standard_normal(min(n, MINUTES - s)))
    idle = awake & (steps == 0) & (rng.random(MINUTES) < 0.3)
    steps[idle] = rng.poisson(8, idle.sum())
    steps[in_bed] = 0.0
    steps = np.round(np.clip(steps, 0, None))

    a = cfg.hr_noise_ar
    noise = lfilter([cfg.hr_noise_sd * np.sqrt(1 - a * a)], [1, -a], rng.standard_normal(MINUTES))
    effort = lfilter([0.3], [1, -0.7], steps)
    hr = (params["hr_base"] + params["hr_stress"] * zs["stress"]
          + cfg.circadian_amplitude * np.cos(2 * np.pi * (m / 60.0 - 16.0) / 24.0)
          + cfg.step_hr * effort - cfg.sleep_hr_drop * in_bed + noise)
    hr = np.round(np.clip(hr, 35, 200))

    worn = np.full(MINUTES, not off)
    if gap_start is not None:
        worn[gap_start:gap_start + gap_len] = False
    hr[~worn] = np.nan
    steps[~worn] = 0.0
    return pd.DataFrame({"timestamp": date + pd.to_timedelta(m, unit="min"), "hr": hr, "steps": steps})


def wristband_streams(subject: str, data: WristbandData) -> pd.DataFrame:
    """Long-format streams under the canonical measure names of :mod:`karun.io`.

    ``HeartRate`` and ``Steps`` per minute; ``SleepMinutes``, ``SleepEfficiency``
    (percent) and ``HRV_RMSSD`` once per night, stamped at wake time.
    """
    mins = data.minutes
    hr = mins.dropna(subset=["hr"])
    parts = [pd.DataFrame({"timestamp": hr["timestamp"], "measure": "HeartRate", "value": hr["hr"]}),
             pd.DataFrame({"timestamp": mins["timestamp"], "measure": "Steps", "value": mins["steps"]})]
    n = data.nights
    for col, name in (("minutes_asleep", "SleepMinutes"), ("efficiency", "SleepEfficiency"),
                      ("rmssd", "HRV_RMSSD")):
        parts.append(pd.DataFrame({"timestamp": n["wake"], "measure": name, "value": n[col]}))
    out = pd.concat(parts, ignore_index=True)
    out.insert(0, "subject", subject)
    out.insert(2, "modality", "wristband")
    return out[["subject", "timestamp", "modality", "measure", "value"]]
