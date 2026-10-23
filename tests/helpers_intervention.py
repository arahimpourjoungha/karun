"""Synthetic intervention studies with planted effects, for the intervention tests."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from precisionwear import Study


def schedule(n_sessions: int, switch: int) -> np.ndarray:
    """Blocked AB schedule: ``switch`` baseline sessions, then treatment."""
    return np.arange(n_sessions) >= switch


def make_study(*, n_subjects: int = 1, n_sessions: int = 20, switch: int | Sequence[int] = 10,
               schedules: Sequence[np.ndarray] | None = None, n_features: int = 10,
               effect: float | Sequence[float] = 0.0, drift: float = 0.0, curvature: float = 0.0,
               subject_drift_sd: float = 0.0, noise: float = 1.0, modality: str = "fnirs", task: str = "nback",
               rng: np.random.Generator | int | None = None) -> Study:
    """Study whose feature f in session k of subject s is

        offset_s,f + (drift + u_s) * k + curvature * (k - K/2)^2 / K
        + effect_f * treated_s,k + noise * e

    ``switch`` is one switch session for everybody (blocked, confounded with
    time) or one per subject (staggered); ``schedules`` overrides both with an
    explicit treated mask per subject (interleaved designs).
    """
    rng = np.random.default_rng(rng)
    switches = np.broadcast_to(np.asarray(switch), (n_subjects,))
    masks = list(schedules) if schedules is not None else [schedule(n_sessions, int(s)) for s in switches]
    eff = np.broadcast_to(np.asarray(effect, float), (n_features,))
    sessions, feats = [], []
    for i, treated in enumerate(masks):
        sb = f"s{i + 1:02d}"
        k = np.arange(treated.size, dtype=float)
        u = rng.normal(0, subject_drift_sd)
        trend = (drift + u) * k + curvature * (k - k.size / 2) ** 2 / k.size
        Y = (rng.normal(0, 1, (n_features, 1)) + trend + eff[:, None] * treated
             + noise * rng.normal(size=(n_features, k.size)))
        sessions.append(pd.DataFrame(dict(
            subject=sb, session=[f"{j + 1}" for j in range(k.size)],
            start=pd.Timestamp("2025-01-06") + pd.to_timedelta(2 * k, unit="D"), end=pd.NaT, task=task,
            phase=np.where(treated, "treatment", "baseline"), order=k + 1)))
        feats.append(pd.DataFrame(dict(
            subject=sb, session=np.tile([f"{j + 1}" for j in range(k.size)], n_features), task=task,
            modality=modality, measure=np.repeat([f"f{f:02d}" for f in range(n_features)], k.size),
            value=Y.ravel())))
    return Study(sessions=pd.concat(sessions, ignore_index=True), features=pd.concat(feats, ignore_index=True))


def add_step_series(study: Study, *, modality: str, measure: str, step_order: dict[str, float], size: float,
                    noise: float = 1.0, task: str = "all", rng: np.random.Generator | int | None = None) -> Study:
    """Add a feature that steps by ``size`` at session order ``step_order[subject]``."""
    rng = np.random.default_rng(rng)
    s = study.sessions.drop_duplicates(["subject", "session"])
    after = s["order"].to_numpy() >= s["subject"].map(step_order).to_numpy()
    return study.add_features(pd.DataFrame(dict(
        subject=s["subject"], session=s["session"], task=task, modality=modality, measure=measure,
        value=size * after + noise * rng.normal(size=len(s)))))
