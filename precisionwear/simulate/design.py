"""The study schedule: subjects, groups, session days and the treatment switch."""
from __future__ import annotations

import zlib

import numpy as np
import pandas as pd

from .config import DesignConfig


def child_rng(seed: int, *names: object) -> np.random.Generator:
    """An independent generator per named component.

    Seeding each component from ``(seed, crc32(name))`` rather than drawing
    everything from one stream keeps components reproducible on their own:
    switching EEG off, or adding a subject's raw files, does not change the
    fNIRS maps generated for the same seed.
    """
    key = [int(seed)] + [zlib.crc32(str(n).encode()) for n in names]
    return np.random.default_rng(key)


def assign_groups(cfg: DesignConfig) -> list[str]:
    names = list(cfg.groups)
    total = sum(cfg.groups.values())
    counts = [int(round(cfg.n_subjects * cfg.groups[g] / total)) for g in names[:-1]]
    counts.append(cfg.n_subjects - sum(counts))
    if min(counts) < 0:
        raise ValueError(f"group proportions {cfg.groups} cannot be met with {cfg.n_subjects} subjects")
    return [g for g, n in zip(names, counts) for _ in range(n)]


def switch_sessions(cfg: DesignConfig, groups: list[str], rng: np.random.Generator) -> list[int | None]:
    """First treatment session (1-based) per subject, or None when never treated."""
    treated = [cfg.treated_groups is None or g in cfg.treated_groups for g in groups]
    n_treated = sum(treated)
    if cfg.stagger is not None:
        lo, hi = cfg.stagger
        if not 2 <= lo <= hi <= cfg.n_sessions:
            raise ValueError(f"stagger {cfg.stagger} must lie within sessions 2..{cfg.n_sessions}")
        slots = list(rng.permutation(np.round(np.linspace(lo, hi, max(n_treated, 1))).astype(int)))
    elif cfg.n_baseline is not None:
        if not 1 <= cfg.n_baseline < cfg.n_sessions:
            raise ValueError(f"n_baseline must be in 1..{cfg.n_sessions - 1}, got {cfg.n_baseline}")
        slots = [cfg.n_baseline + 1] * n_treated
    else:
        return [None] * len(groups)
    it = iter(slots)
    return [int(next(it)) if t else None for t in treated]


def build_schedule(cfg: DesignConfig, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Subjects table and one row per subject x session (task rows are added later).

    Returns
    -------
    subjects : DataFrame
        subject (numeric ids from ``1001``, as study id schemes and folder names use), group, enrolled (date of study day 0), switch_session,
        treatment_start_day (first treated study day: the day after the last
        baseline session), n_days.
    visits : DataFrame
        subject, session, order, day, date, start (session start time), phase, treated.
    """
    groups = assign_groups(cfg)
    rng = child_rng(seed, "design")
    switches = switch_sessions(cfg, groups, rng)
    start = pd.Timestamp(cfg.start_date)
    subj_rows, visit_rows = [], []
    for i, (g, k) in enumerate(zip(groups, switches)):
        subject = str(1001 + i)
        enrolled = start + pd.Timedelta(days=int(rng.integers(0, cfg.enrolment_spread_days + 1)))
        gaps = cfg.gap_days_min + np.round(
            rng.gamma(2.0, max(cfg.gap_days_mean - cfg.gap_days_min, 0.0) / 2.0, cfg.n_sessions - 1))
        days = cfg.lead_in_days + np.concatenate([[0], np.cumsum(gaps)]).astype(int)
        hours = rng.uniform(*cfg.session_hours, cfg.n_sessions)
        minutes = np.round(hours * 12) * 5            # to the nearest 5 minutes
        t_start = None if k is None else int(days[k - 2]) + 1
        for s in range(cfg.n_sessions):
            treated = k is not None and s + 1 >= k
            visit_rows.append({
                "subject": subject, "session": str(s + 1), "order": float(s + 1), "day": int(days[s]),
                "date": enrolled + pd.Timedelta(days=int(days[s])),
                "start": enrolled + pd.Timedelta(days=int(days[s]), minutes=float(minutes[s])),
                "phase": "treatment" if treated else "baseline", "treated": treated})
        subj_rows.append({"subject": subject, "group": g, "enrolled": enrolled, "switch_session": k,
                          "treatment_start_day": t_start, "n_days": int(days[-1]) + 2})
    subjects = pd.DataFrame(subj_rows)
    subjects["switch_session"] = subjects["switch_session"].astype("Int64")
    subjects["treatment_start_day"] = subjects["treatment_start_day"].astype("Int64")
    return subjects, pd.DataFrame(visit_rows)


def session_table(visits: pd.DataFrame, tasks: tuple[str, ...], task_minutes: float) -> pd.DataFrame:
    """The :class:`~precisionwear.Study` sessions table: one row per task, run back to back."""
    gap = pd.Timedelta(minutes=2)
    length = pd.Timedelta(minutes=task_minutes)
    rows = []
    for v in visits.itertuples():
        for j, task in enumerate(tasks):
            t0 = v.start + j * (length + gap)
            rows.append({"subject": v.subject, "session": v.session, "start": t0, "end": t0 + length,
                         "task": task, "phase": v.phase, "order": v.order})
    return pd.DataFrame(rows)
