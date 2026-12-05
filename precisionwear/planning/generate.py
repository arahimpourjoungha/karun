"""One simulated study per design cell and replicate, from :mod:`precisionwear.simulate`.

A :class:`~precisionwear.planning.Scenario` and a
:class:`~precisionwear.planning.Design` are translated into a
:class:`~precisionwear.simulate.StudyConfig` (the null preset with one task,
fNIRS activation only, and the scenario's effects on that map family, scaled
from within-person SD units to map units). Two engines generate it:

``"simulate"``  :func:`~precisionwear.simulate.simulate_study` itself: every
                modality (wristband, EMA, behaviour, connectivity) is
                generated, as in a real study, and then ignored.
``"maps"``      only the components the planner's analyses read: the
                schedule, the latent states and the activation maps, drawn
                by the simulator's own functions from the same seeded
                streams. For a given seed the maps are *identical* to those
                of ``"simulate"``; it is several times faster because the
                diffusion-model behaviour and the wristband/EMA streams are
                skipped.

Three things are added on top of what the simulator plants, the same way for
both engines: a saturating drift (the simulator's drift is linear), the
session-level EMA predictor of the coupling analysis, and sessions missing
completely at random.

The EMA predictor is the mean of the prompts answered on the session day,
each ``L z + sqrt(1 - L^2) eps`` with ``L = ema_loading`` -- the simulator's
latent-response model before ordinal coarsening -- and the number answered
binomial(prompts_per_day, compliance). Sessions with no answered prompt have
no predictor. Its within-person regression slope on the region therefore is
not the latent coupling but the latent coupling attenuated by the EMA's
reliability (:func:`ema_attenuation`), and that is the estimand the coupling
analysis is scored against.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Literal

import numpy as np
import pandas as pd
from scipy import stats
from wnirs.analysis import SessionMeasure

from ..core import Study
from ..simulate import MapEffects, MapTruth, StudyConfig, fnirs_channels, null_config, simulate_study
from ..simulate.design import build_schedule, child_rng
from ..simulate.maps import simulate_maps
from ..simulate.states import draw_dynamics, simulate_states
from ..simulate.study import FNIRS_ACTIVATION, _summaries
from .scenario import Design, Scenario

Engine = Literal["maps", "simulate"]
EMA_MEASURE = "mood"
"""The coupling predictor is the feature ``ema:mood`` (session-day mean of a mood item)."""


@dataclass
class Generated:
    """A simulated study and what the planner needs to score analyses of it.

    ``unit`` is map units per scenario SD unit; ``truth`` the
    :class:`~precisionwear.simulate.MapTruth` of the activation family
    (variance components, per-person planted effects).
    """
    study: Study
    truth: MapTruth
    scenario: Scenario
    design: Design
    unit: float
    seed: int
    skeleton: "Skeleton | None" = None


def study_config(scenario: Scenario, design: Design, seed: int) -> StudyConfig:
    """The simulator configuration of one design cell, effects scaled to map units."""
    u = scenario.unit()
    if design.schedule == "none":
        timing = dict(n_baseline=None, stagger=None)
    elif design.schedule == "blocked":
        timing = dict(n_baseline=design.n_baseline(), stagger=None)
    else:
        lo, hi = design.switch_range()
        timing = dict(n_baseline=None, stagger=(lo, hi) if hi > lo else None)
        if hi == lo:
            timing["n_baseline"] = lo - 1
    if design.n_arms == 2:
        arms = dict(groups={"control": 0.5, "treated": 0.5}, treated_groups=("treated",))
    else:
        arms = dict(groups={"treated": 1.0}, treated_groups=None)
    cfg = null_config(n_subjects=design.n_subjects, n_sessions=design.n_sessions, tasks=(scenario.task,),
                      minute_coverage="none", gap_days_mean=design.gap_days, seed=int(seed), **timing, **arms)
    cfg.brain.eeg = False
    linear = scenario.drift_shape == "linear"
    cfg.brain.fnirs_activation = MapEffects(
        **scenario.components(), responsive=(scenario.region,),
        coupling={"mood": scenario.coupling * u} if scenario.coupling else {},
        coupling_sd=scenario.coupling_sd * u, coupling_spatial_sd=0.0,
        growth=scenario.drift * u if linear else 0.0, growth_sd=scenario.drift_sd * u if linear else 0.0,
        change_prob=scenario.change_prob if scenario.change_size else 0.0, change_size=scenario.change_size * u,
        intervention=scenario.treatment * u, intervention_sd=scenario.treatment_sd * u,
        responder_rate=scenario.responder_rate, delay=scenario.delay, ramp=scenario.ramp)
    cfg.ema.compliance = design.compliance
    cfg.ema.prompts_per_day = scenario.prompts_per_day
    return cfg


def generate(scenario: Scenario, design: Design, seed: int, *, engine: Engine = "maps",
             skeleton: "Skeleton | None" = None) -> Generated:
    """Simulate one study of ``design`` under ``scenario``.

    ``skeleton`` (engine ``"maps"`` only) reuses the schedule and latent
    states of an earlier call with the same design and seed -- they do not
    depend on the scenario's map effects -- so that a null and an effect
    scenario share them without drawing them twice.
    """
    cfg = study_config(scenario, design, seed)
    key = ("fnirs", scenario.task, FNIRS_ACTIVATION)
    if engine == "simulate":
        sim = simulate_study(cfg)
        study, truth, visits = sim.study, sim.truth.maps[key], sim.truth.visits
    elif engine == "maps":
        skeleton = skeleton if skeleton is not None else _skeleton(cfg)
        study, truth = _maps_only(cfg, key, skeleton)
        visits = skeleton.visits
    else:
        raise ValueError(f"engine must be 'maps' or 'simulate', not {engine!r}.")
    unit = scenario.unit()
    if scenario.drift_shape == "saturating" and (scenario.drift or scenario.drift_sd):
        _add_saturating_drift(study, key, visits, scenario, unit, child_rng(seed, "planning", "drift"))
    study.add_features(_ema_feature(visits, scenario, design, child_rng(seed, "planning", "ema")))
    if design.missing > 0:
        study = _drop_sessions(study, design.missing, child_rng(seed, "planning", "missing"))
    return Generated(study=study, truth=truth, scenario=scenario, design=design, unit=unit, seed=int(seed),
                     skeleton=skeleton)


@dataclass
class Skeleton:
    """Schedule and latent states of one simulated study (what does not depend on the map effects).

    ``z``: within-person standardised states on each session day, (subjects, sessions, states).
    """
    subjects: pd.DataFrame
    visits: pd.DataFrame
    sessions: pd.DataFrame
    z: np.ndarray
    u: np.ndarray
    R_mean: np.ndarray


@lru_cache(maxsize=1)
def _channel_table() -> pd.DataFrame:
    return fnirs_channels()


def channels() -> pd.DataFrame:
    """The simulator's fNIRS channel table (read once per process)."""
    return _channel_table().copy()


def _skeleton(cfg: StudyConfig) -> Skeleton:
    """Schedule and states, drawn from the same seeded streams as :func:`simulate_study` draws them."""
    seed, names = cfg.seed, cfg.states.names
    subjects, visits = build_schedule(cfg.design, seed)
    dyns = draw_dynamics(cfg.states, list(subjects["group"]), seed)
    visits["weeks"] = (visits["day"] - visits.groupby("subject")["day"].transform("min")) / 7.0
    shift = np.asarray(cfg.states.intervention_shift, float)
    z = []
    for sid, row, dyn, (_, days) in zip(subjects["subject"], subjects.itertuples(), dyns,
                                        visits.groupby("subject", sort=False)["day"]):
        tsd = row.treatment_start_day
        zz = simulate_states(dyn, row.n_days, None if pd.isna(tsd) else int(tsd), shift,
                             child_rng(seed, "states", sid))[1]
        z.append(zz[days.to_numpy()])
    z = np.stack(z)
    for j, k in enumerate(names):
        visits[f"{k}_z"] = z[:, :, j].ravel()
    minutes = pd.Timedelta(minutes=cfg.design.task_minutes)
    sessions = pd.DataFrame({"subject": visits["subject"], "session": visits["session"], "start": visits["start"],
                             "end": visits["start"] + minutes, "task": cfg.design.tasks[0],
                             "phase": visits["phase"], "order": visits["order"]})
    return Skeleton(subjects=subjects, visits=visits, sessions=sessions, z=z, u=np.vstack([d.u for d in dyns]),
                    R_mean=np.mean([d.R for d in dyns], axis=0))


def _maps_only(cfg: StudyConfig, key: tuple[str, str, str], sk: Skeleton) -> tuple[Study, MapTruth]:
    """The activation maps and their region features, as :func:`simulate_study` names and draws them."""
    I, S = sk.z.shape[:2]
    fx = cfg.brain.fnirs_activation
    if fx.lag_days:
        raise ValueError("the planner's coupling is same-day (lag_days = 0).")
    ch = channels()
    nodes, regions = list(ch["label"]), list(ch["region"])
    v = sk.visits
    truth = simulate_maps(fx, modality=key[0], task=key[1], measure=key[2], nodes=nodes, regions=regions,
                          is_matrix=False, subjects=sk.subjects, order=v["order"].to_numpy().reshape(I, S),
                          weeks=v["weeks"].to_numpy().reshape(I, S), z=sk.z, u=sk.u, R_mean=sk.R_mean,
                          states=cfg.states.names, rng=child_rng(cfg.seed, "maps", *key))
    obs = truth.observed.reshape(I * S, -1)
    subj, sess = v["subject"].to_numpy(), v["session"].to_numpy()
    summaries = _summaries(key[0], key[2], obs, regions, False)
    feats = pd.DataFrame({"subject": np.tile(subj, len(summaries)), "session": np.tile(sess, len(summaries)),
                          "task": key[1], "modality": key[0], "measure": np.repeat(list(summaries), I * S),
                          "value": np.concatenate(list(summaries.values()))})
    when = v["start"].to_numpy("datetime64[ns]")
    maps = [SessionMeasure(subject=s, session=e, measure=x, task=key[1], order=float(o), datetime=t)
            for s, e, o, x, t in zip(subj, sess, v["order"].to_numpy(float), obs, when)]
    study = Study(participants=sk.subjects[["subject", "group"]].copy(), sessions=sk.sessions.copy(),
                  features=feats, maps={key: maps},
                  meta={"simulated": True, "seed": cfg.seed, "fnirs_channels": ch, "states": cfg.states.names})
    return study, truth


def _add_saturating_drift(study: Study, key, visits: pd.DataFrame, scenario: Scenario, unit: float,
                          rng: np.random.Generator) -> None:
    """Add ``D_i (1 - exp(-weeks / tau))`` to every channel of the family and to its region features."""
    subj = visits["subject"].drop_duplicates().to_numpy()
    D = dict(zip(subj, unit * (scenario.drift + scenario.drift_sd * rng.standard_normal(len(subj)))))
    off = {(s, e): D[s] * (1 - np.exp(-w / scenario.drift_tau))
           for s, e, w in zip(visits["subject"], visits["session"], visits["weeks"])}
    study.maps[key] = [replace(m, measure=m.measure + off[(str(m.subject), str(m.session))]) for m in study.maps[key]]
    f = study.features
    sel = (f["modality"] == key[0]) & (f["task"] == key[1]) & f["measure"].str.startswith(key[2] + "/")
    shift = [off[(s, e)] for s, e in zip(f.loc[sel, "subject"], f.loc[sel, "session"])]
    study.features.loc[sel, "value"] = f.loc[sel, "value"].to_numpy(float) + np.asarray(shift, float)


def _ema_feature(visits: pd.DataFrame, scenario: Scenario, design: Design, rng: np.random.Generator) -> pd.DataFrame:
    L = scenario.ema_loading
    m = rng.binomial(scenario.prompts_per_day, design.compliance, len(visits))
    ok = m > 0
    x = L * visits["mood_z"].to_numpy() + np.sqrt((1 - L**2) / np.maximum(m, 1)) * rng.standard_normal(len(visits))
    return pd.DataFrame({"subject": visits["subject"][ok], "session": visits["session"][ok], "task": "all",
                         "modality": "ema", "measure": EMA_MEASURE, "value": x[ok]})


def ema_attenuation(scenario: Scenario, design: Design) -> float:
    """Slope of the region on the EMA session mean per unit of latent coupling.

    ``cov(x, z) / var(x) = L / (L^2 + (1 - L^2) E[1/m | m >= 1])`` for a
    session-day mean of ``m ~ binomial(prompts, compliance)`` answered
    prompts (z has unit within-person variance); the regression of the
    region on ``x`` estimates ``coupling * unit`` times this.
    """
    L, P = scenario.ema_loading, scenario.prompts_per_day
    m = np.arange(1, P + 1)
    w = stats.binom.pmf(m, P, design.compliance)
    inv_m = float(np.sum(w / m) / w.sum())
    return float(L / (L**2 + (1 - L**2) * inv_m))


def _drop_sessions(study: Study, p: float, rng: np.random.Generator) -> Study:
    """Lose each subject x session with probability ``p`` (missing completely at random)."""
    s = study.sessions.drop_duplicates(["subject", "session"])
    keep_idx = pd.MultiIndex.from_frame(s.loc[rng.random(len(s)) >= p, ["subject", "session"]].astype(str))
    keep = set(keep_idx)

    def sel(df: pd.DataFrame) -> pd.DataFrame:
        return df[pd.MultiIndex.from_arrays([df["subject"].astype(str), df["session"].astype(str)]).isin(keep_idx)]

    maps = {k: [m for m in v if (str(m.subject), str(m.session)) in keep] for k, v in study.maps.items()}
    return Study(participants=study.participants, sessions=sel(study.sessions), features=sel(study.features),
                 maps={k: v for k, v in maps.items() if v}, meta=dict(study.meta))
