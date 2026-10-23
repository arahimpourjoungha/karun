"""Small synthetic-study generators with planted ground truth for the design, longitudinal and coupling tests."""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from wnirs.analysis import SessionMeasure

from precisionwear import Study

MAP_KEY = ("fnirs", "nback", "hbo_beta")


def subject_ids(n: int) -> list[str]:
    return [f"s{i + 1:02d}" for i in range(n)]


def sessions_table(n_subjects: int, n_sessions: int | Sequence[int], *,
                   phases: Sequence[str] | None = None, drop: Mapping[str, Sequence[int]] | None = None,
                   start: str = "2026-01-05") -> pd.DataFrame:
    """Daily sessions numbered 1..n per subject; ``drop`` removes session numbers (gaps)."""
    counts = [n_sessions] * n_subjects if np.isscalar(n_sessions) else list(n_sessions)
    rows = []
    for sb, n in zip(subject_ids(n_subjects), counts):
        for k in range(1, n + 1):
            if drop and k in drop.get(sb, ()):
                continue
            rows.append(dict(subject=sb, session=str(k), start=pd.Timestamp(start) + pd.Timedelta(days=k - 1),
                             order=float(k), phase=None if phases is None else phases[k - 1]))
    s = pd.DataFrame(rows)
    s["end"] = s["start"] + pd.Timedelta(minutes=45)
    s["task"] = "all"
    return s


def feature_study(values: Mapping[str, np.ndarray], *, modality: str = "ema",
                  phases: Sequence[str] | None = None, groups: Sequence[str] | None = None,
                  drop: Mapping[str, Sequence[int]] | None = None) -> Study:
    """A study whose features are given as (n_subjects, n_sessions) arrays, NaN for missing."""
    first = np.asarray(next(iter(values.values())))
    n_subj, n_sess = first.shape
    sessions = sessions_table(n_subj, n_sess, phases=phases, drop=drop)
    rows = []
    for name, V in values.items():
        mod, meas = name.split(":", 1) if ":" in name else (modality, name)
        for i, sb in enumerate(subject_ids(n_subj)):
            for k in range(n_sess):
                if drop and k + 1 in drop.get(sb, ()):
                    continue
                rows.append(dict(subject=sb, session=str(k + 1), task="all", modality=mod, measure=meas,
                                 value=float(V[i, k])))
    participants = pd.DataFrame({"subject": subject_ids(n_subj),
                                 "group": list(groups) if groups is not None else [None] * n_subj})
    return Study(participants=participants, sessions=sessions, features=pd.DataFrame(rows))


def map_study(rng: np.random.Generator, n_subjects: int, n_sessions: int, n_elements: int, *,
              var_p: float = 0.0, var_ps: float = 0.0, var_c: float = 0.0, var_pc: float = 0.0,
              var_e: float = 1.0, key: tuple[str, str, str] = MAP_KEY) -> Study:
    """Session maps from y = p + ps + c + pc + e with the given variance components."""
    p = rng.normal(0, np.sqrt(var_p), n_subjects)
    c = rng.normal(0, np.sqrt(var_c), n_elements)
    pc = rng.normal(0, np.sqrt(var_pc), (n_subjects, n_elements))
    maps = []
    for i, sb in enumerate(subject_ids(n_subjects)):
        for k in range(n_sessions):
            y = p[i] + rng.normal(0, np.sqrt(var_ps)) + c + pc[i] + rng.normal(0, np.sqrt(var_e), n_elements)
            maps.append(SessionMeasure(subject=sb, session=str(k + 1), measure=y, task=key[1]))
    st = Study(sessions=sessions_table(n_subjects, n_sessions))
    st.add_maps(*key, maps)
    return st


def two_level(rng: np.random.Generator, n_subjects: int, n_sessions: int, sd_between: float,
              sd_within: float, mean: float = 0.0) -> np.ndarray:
    """mean + person effect + occasion noise, (n_subjects, n_sessions)."""
    return (mean + rng.normal(0, sd_between, (n_subjects, 1))
            + rng.normal(0, sd_within, (n_subjects, n_sessions)))
