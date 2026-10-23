"""Small simulated studies and datasets shared by the ml tests (cached per process)."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from precisionwear import Study
from precisionwear.ml import daily_panel, make_dataset, oracle_dataset
from precisionwear.simulate import demo_study, null_study

MOOD = {"ema:happy": 1, "ema:sad": -1}


@lru_cache(maxsize=None)
def simulated(kind: str, seed: int = 0, n_subjects: int = 12, n_sessions: int = 24):
    f = demo_study if kind == "demo" else null_study
    return f(seed=seed, n_subjects=n_subjects, n_sessions=n_sessions, minute_coverage="all")


@lru_cache(maxsize=None)
def mood_dataset(kind: str, seed: int = 0, n_subjects: int = 12, n_sessions: int = 24, lags: int = 2):
    sim = simulated(kind, seed, n_subjects, n_sessions)
    panel = daily_panel(sim.study).composite("ema:mood", MOOD)
    return oracle_dataset(make_dataset(panel, "ema:mood", lags=lags), sim.truth, ["mood"])


def ar1_study(n_subjects: int = 8, n_days: int = 60, phi: float = 0.6, coupling: float = 0.0,
              seed: int = 0) -> Study:
    """Daily EMA ``y`` following a person-specific AR(1) and a daily ``x`` that leads it by one day.

    ``y_t = m_i + phi (y_{t-1} - m_i) + coupling * x_{t-1} + e_t``; ``x`` is
    white noise. One prompt per day at noon, so a day's mean is the value.
    """
    rng = np.random.default_rng(seed)
    rows = []
    day0 = pd.Timestamp("2026-01-05")
    for i in range(n_subjects):
        m = rng.normal(4, 1)
        x = rng.standard_normal(n_days)
        y = np.empty(n_days)
        y[0] = m
        for t in range(1, n_days):
            y[t] = m + phi * (y[t - 1] - m) + coupling * x[t - 1] + 0.5 * rng.standard_normal()
        ts = day0 + pd.to_timedelta(np.arange(n_days), unit="D") + pd.Timedelta(hours=12)
        for name, v in (("y", y), ("x", x)):
            rows.append(pd.DataFrame({"subject": f"S{i}", "timestamp": ts, "modality": "ema", "measure": name,
                                      "value": v}))
    return Study(streams=pd.concat(rows, ignore_index=True))
