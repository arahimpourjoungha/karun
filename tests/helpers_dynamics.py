"""Synthetic VAR data with known matrices for the dynamics tests."""
from __future__ import annotations

import numpy as np
import pandas as pd

from precisionwear import Study
from precisionwear.dynamics import Panel, PersonSeries

A3 = np.array([[0.40, 0.00, 0.00],
               [0.30, 0.30, 0.00],
               [0.00, -0.30, 0.20]])      # chain y0 -> y1 -> y2, all lag 1
NAMES = ["wristband:sleep", "ema:stress", "fnirs:pfc"]


def simulate_var(A: np.ndarray, T: int, rng: np.random.Generator, *, sigma: np.ndarray | None = None,
                 c: np.ndarray | None = None, burn: int = 50) -> np.ndarray:
    """(T, K) draw from y_t = c + sum_l A_l y_{t-l} + e_t; A is (K, K) or (p, K, K)."""
    A = np.asarray(A, float)
    A = A[None] if A.ndim == 2 else A
    p, K, _ = A.shape
    S = np.eye(K) if sigma is None else sigma
    c = np.zeros(K) if c is None else c
    E = rng.multivariate_normal(np.zeros(K), S, T + burn)
    y = np.zeros((T + burn, K))
    for t in range(p, T + burn):
        y[t] = c + E[t] + sum(A[l] @ y[t - l - 1] for l in range(p))
    return y[burn:]


def mask(Y: np.ndarray, rate: float, rng: np.random.Generator) -> np.ndarray:
    """Drop whole time points (a missed session) at random."""
    Y = Y.copy()
    Y[rng.random(len(Y)) < rate] = np.nan
    return Y


def person_matrices(A: np.ndarray, sd: float, n: int, rng: np.random.Generator) -> np.ndarray:
    """n person-specific matrices around A, rescaled where needed to stay stationary."""
    out = []
    while len(out) < n:
        Ai = A + sd * rng.standard_normal(A.shape)
        if np.max(np.abs(np.linalg.eigvals(Ai))) < 0.9:
            out.append(Ai)
    return np.stack(out)


def simulate_panel(A: np.ndarray, n: int, T: int, rng: np.random.Generator, *, sd: float = 0.0,
                   missing: float = 0.0, mean_sd: float = 0.0) -> tuple[Panel, np.ndarray, np.ndarray]:
    """Panel of n people, person matrices A_i ~ A + N(0, sd^2), random person means.

    Returns the panel, the (n, K, K) true person matrices and the (n, K) true means.
    """
    K = A.shape[0]
    As = person_matrices(A, sd, n, rng) if sd > 0 else np.repeat(A[None], n, 0)
    mus = mean_sd * rng.standard_normal((n, K))
    persons = []
    for i in range(n):
        mu = mus[i]
        Y = simulate_var(As[i], T, rng, c=(np.eye(K) - As[i]) @ mu)
        persons.append(PersonSeries(f"s{i:02d}", mask(Y, missing, rng), [f"y{k}" for k in range(K)]))
    return Panel(persons, [f"y{k}" for k in range(K)]), As, mus


def study_from_arrays(arrays: dict[str, np.ndarray], names: list[str] = NAMES,
                      skip: dict[str, list[int]] | None = None) -> Study:
    """Study whose features are the given (T, K) series, one session per step.

    ``skip`` lists session steps never recorded per subject: they get no
    session row, but later sessions keep their planned ``order``.
    """
    skip = skip or {}
    sess, feats = [], []
    for sid, Y in arrays.items():
        for t in range(len(Y)):
            if t in skip.get(sid, []):
                continue
            ses = f"ses{t:02d}"
            sess.append(dict(subject=sid, session=ses, start=pd.Timestamp("2026-01-05") + pd.Timedelta(days=t),
                             order=t + 1))
            for k, name in enumerate(names):
                mod, meas = name.split(":")
                feats.append(dict(subject=sid, session=ses, modality=mod, measure=meas, value=Y[t, k]))
    return Study(sessions=pd.DataFrame(sess), features=pd.DataFrame(feats))
