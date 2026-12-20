"""Task performance from a Wiener diffusion process with known parameters per session."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import BehaviourConfig


def trial_schedule(conditions: dict[str, float], cfg: BehaviourConfig) -> pd.DataFrame:
    """Blocked design on the recording clock: blocks of ``block_trials`` trials cycle through the conditions.

    The first block starts at 20 s; blocks are separated by ``rest_between_blocks``.
    """
    names = list(conditions)
    n_blocks = int(np.ceil(cfg.trials_per_condition / cfg.block_trials)) * len(names)
    rows, t = [], 20.0
    remaining = {c: cfg.trials_per_condition for c in names}
    for b in range(n_blocks):
        c = names[b % len(names)]
        n = min(cfg.block_trials, remaining[c])
        remaining[c] -= n
        for j in range(n):
            rows.append({"block": b + 1, "condition": c, "onset": round(t + j * cfg.isi, 3),
                         "duration": cfg.stimulus_duration})
        t += n * cfg.isi + cfg.rest_between_blocks
    out = pd.DataFrame(rows)
    out.insert(0, "trial", np.arange(1, len(out) + 1))
    return out


def recording_length(schedule: pd.DataFrame) -> float:
    """Seconds of recording a schedule needs: the last trial's end plus 20 s of recovery."""
    return float((schedule["onset"] + schedule["duration"]).max() + 20.0) if len(schedule) else 120.0


def simulate_diffusion(v: np.ndarray, a: np.ndarray, ter: np.ndarray, rng: np.random.Generator, *,
                       s: float = 0.1, dt: float = 0.001, max_rt: float = 3.0,
                       chunk: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """First-passage times of a Wiener process started midway between 0 and ``a``.

    Euler steps of ``dt`` (1 ms by default; the overshoot bias in drift is a
    fraction of a percent at EZ parameter values). Trials still undecided at
    ``max_rt`` are non-responses: RT 0 and incorrect, as task software
    records them. Returns ``(rt, correct)`` in seconds.
    """
    n = v.size
    x = a / 2.0
    t = np.zeros(n)
    done = np.zeros(n, bool)
    upper = np.zeros(n, bool)
    active = np.arange(n)
    sq = s * np.sqrt(dt)
    n_steps = int(np.ceil(max_rt / dt))
    for start in range(0, n_steps, chunk):
        if not active.size:
            break
        k = min(chunk, n_steps - start)
        path = x[active, None] + np.cumsum(v[active, None] * dt + sq * rng.standard_normal((active.size, k)), axis=1)
        hit_up, hit_lo = path >= a[active, None], path <= 0
        hit = hit_up | hit_lo
        any_hit = hit.any(axis=1)
        first = hit.argmax(axis=1)
        idx = active[any_hit]
        t[idx] = (start + first[any_hit] + 1) * dt
        upper[idx] = hit_up[any_hit, first[any_hit]]
        done[idx] = True
        x[active] = path[:, -1]
        active = active[~any_hit]
    rt = np.where(done, t + ter, 0.0)
    return np.round(rt, 3), upper & done


def subject_parameters(cfg: BehaviourConfig, groups: list[str], rng: np.random.Generator) -> pd.DataFrame:
    n = len(groups)
    return pd.DataFrame({
        "v": cfg.drift + np.array([cfg.group_drift.get(g, 0.0) for g in groups]) + cfg.drift_sd * rng.standard_normal(n),
        "a": np.clip(cfg.boundary + cfg.boundary_sd * rng.standard_normal(n), 0.06, None),
        "ter": np.clip(cfg.ter + cfg.ter_sd * rng.standard_normal(n), 0.2, None)})


def simulate_behaviour(cfg: BehaviourConfig, tasks: tuple[str, ...], subjects: pd.DataFrame,
                       visits: pd.DataFrame, z_session: np.ndarray, states: tuple[str, ...],
                       rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Session parameters, trials and session features for every task that has conditions.

    Drift in session ``s`` of subject ``i``, condition ``c``::

        v = v_i + offset_c + sum_k b_k z_k(s) + practice * weeks(s) + delta_v * treated(s) + N(0, sd_v)

    Boundary and non-decision time carry only person levels and small
    session noise, so a change in performance is a change in drift by design.

    Returns
    -------
    truth : DataFrame
        subject, session, task, condition, v, a, ter -- the parameters each trial was drawn from.
    trials : DataFrame
        subject, session, task, trial, block, condition, onset, duration, rt, correct.
    features : DataFrame
        Study features (modality ``behaviour``): accuracy, rt_mean and rt_sd of correct trials, per task.
    person : DataFrame
        subject, v, a, ter -- the person levels before session effects.
    """
    person = subject_parameters(cfg, list(subjects["group"]), rng).set_index(subjects["subject"].to_numpy())
    coupling = sum(cfg.drift_coupling.get(k, 0.0) * z_session[:, j] for j, k in enumerate(states))
    n = len(visits)
    v_sess = (person.loc[visits["subject"], "v"].to_numpy() + coupling
              + cfg.practice_per_week * visits["weeks"].to_numpy()
              + cfg.intervention_drift * visits["treated"].to_numpy()
              + cfg.session_drift_sd * rng.standard_normal(n))
    a_sess = np.clip(person.loc[visits["subject"], "a"].to_numpy() + cfg.session_boundary_sd * rng.standard_normal(n),
                     0.05, None)
    t_sess = np.clip(person.loc[visits["subject"], "ter"].to_numpy() + cfg.session_ter_sd * rng.standard_normal(n),
                     0.15, None)

    truth_rows, trial_frames = [], []
    for task in tasks:
        if task not in cfg.conditions:
            continue
        sched = trial_schedule(cfg.conditions[task], cfg)
        offset = sched["condition"].map(cfg.conditions[task]).to_numpy()
        T = len(sched)
        v = (v_sess[:, None] + offset[None, :]).ravel()
        a = np.repeat(a_sess, T)
        ter = np.repeat(t_sess, T)
        rt, correct = simulate_diffusion(v, a, ter, rng, s=cfg.s, dt=cfg.dt, max_rt=cfg.max_rt)
        tr = pd.concat([sched] * n, ignore_index=True)
        tr.insert(0, "task", task)
        tr.insert(0, "session", np.repeat(visits["session"].to_numpy(), T))
        tr.insert(0, "subject", np.repeat(visits["subject"].to_numpy(), T))
        tr["rt"], tr["correct"] = rt, correct
        trial_frames.append(tr)
        for c, off in cfg.conditions[task].items():
            truth_rows.append(pd.DataFrame({"subject": visits["subject"].to_numpy(),
                                            "session": visits["session"].to_numpy(), "task": task,
                                            "condition": c, "v": v_sess + off, "a": a_sess, "ter": t_sess}))
    if not trial_frames:
        empty = pd.DataFrame(columns=["subject", "session", "task", "modality", "measure", "value"])
        return pd.DataFrame(), pd.DataFrame(), empty, person.rename_axis("subject").reset_index()
    trials = pd.concat(trial_frames, ignore_index=True)
    truth = pd.concat(truth_rows, ignore_index=True)
    ok = trials.assign(rt_ok=trials["rt"].where(trials["correct"]))
    g = ok.groupby(["subject", "session", "task"], sort=False)
    feats = pd.DataFrame({"accuracy": g["correct"].mean(), "rt_mean": g["rt_ok"].mean(),
                          "rt_sd": g["rt_ok"].std()}).reset_index()
    features = feats.melt(id_vars=["subject", "session", "task"], var_name="measure")
    features.insert(3, "modality", "behaviour")
    return truth, trials, features, person.rename_axis("subject").reset_index()
