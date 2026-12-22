"""Assemble a simulated study: run every generator and pack Study plus GroundTruth."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from wnirs.analysis import SessionMeasure

from ..core import Study
from ..eeg.sessions import connectivity_map_name, power_map_name
from ..fnirs.adapter import TASK_CONTRAST, feature_name
from .behaviour import simulate_behaviour
from .config import StudyConfig
from .design import build_schedule, child_rng, session_table
from .ema import check_items, ema_streams, simulate_ema
from .maps import MapTruth, fnirs_channels, simulate_maps
from .states import draw_dynamics, simulate_intraday, simulate_states
from .truth import GroundTruth
from .wristband import WristbandData, simulate_wristband, wristband_streams


@dataclass
class SimulatedStudy:
    """A simulated study and the truth it was generated from.

    ``study`` is an ordinary :class:`~karun.Study`; nothing in it
    reveals the truth beyond what a real study would record. ``trials`` holds
    the trial-level behaviour (also in ``study.meta["trials"]``).
    """
    study: Study
    truth: GroundTruth
    trials: pd.DataFrame
    wristband: dict[str, WristbandData] = field(repr=False, default_factory=dict)

    def write_raw(self, folder: str | Path, *, modalities: Iterable[str] = ("wristband", "ema", "fnirs", "eeg"),
                  subjects: Iterable[str] | None = None, sessions: Iterable[str | int] | None = None,
                  eeg_seconds: float = 30.0, ema_per_subject: bool = True) -> pd.DataFrame:
        """Write the study as the raw files devices and survey tools export.

        See :mod:`karun.simulate.raw` for every format. ``subjects``
        and ``sessions`` restrict what is written (brain recordings are by
        far the largest files). ``ema_per_subject=False`` writes one
        study-wide EMA export instead of one per subject. Returns a manifest: subject, session, task,
        modality, kind, path.
        """
        from .raw import write_study
        return write_study(self, Path(folder), modalities=tuple(modalities),
                           subjects=None if subjects is None else [str(s) for s in subjects],
                           sessions=None if sessions is None else [str(s) for s in sessions],
                           eeg_seconds=eeg_seconds, ema_per_subject=ema_per_subject)


def _check(cfg: StudyConfig) -> None:
    d = cfg.design
    if d.n_subjects < 1 or d.n_sessions < 2:
        raise ValueError("a study needs at least one subject and two sessions")
    lag = max(cfg.brain.fnirs_activation.lag_days, cfg.brain.fnirs_connectivity.lag_days,
              cfg.brain.eeg_power.lag_days, cfg.brain.eeg_connectivity.lag_days)
    if lag > d.lead_in_days:
        raise ValueError(f"a {lag}-day coupling lag needs at least {lag} lead-in days, got {d.lead_in_days}")
    check_items(cfg.ema, cfg.states.names)


def simulate_study(config: StudyConfig | None = None, seed: int | None = None) -> SimulatedStudy:
    """Generate a dense-sampled multimodal longitudinal study with known ground truth.

    Parameters
    ----------
    config : StudyConfig, optional
        Defaults to :class:`StudyConfig` (a moderately rich study). The
        presets in :mod:`karun.simulate.presets` cover the common cases.
    seed : int, optional
        Overrides ``config.seed``. Every component draws from its own stream
        seeded by ``(seed, component name)``, so results are reproducible
        and switching one modality off leaves the others unchanged.

    Returns
    -------
    SimulatedStudy
    """
    cfg = copy.deepcopy(config) if config is not None else StudyConfig()
    if seed is not None:
        cfg.seed = int(seed)
    _check(cfg)
    seed = cfg.seed
    names = cfg.states.names
    K = len(names)

    subjects, visits = build_schedule(cfg.design, seed)
    groups = list(subjects["group"])
    dyns = draw_dynamics(cfg.states, groups, seed)
    subj_ids = list(subjects["subject"])
    I, S = len(subj_ids), cfg.design.n_sessions
    visits["weeks"] = (visits["day"] - visits.groupby("subject")["day"].transform("min")) / 7.0

    daily_frames, z_by_subject = [], {}
    for sid, row, dyn in zip(subj_ids, subjects.itertuples(), dyns):
        tsd = row.treatment_start_day
        x, z, treated = simulate_states(dyn, row.n_days, None if pd.isna(tsd) else int(tsd),
                                        np.asarray(cfg.states.intervention_shift, float),
                                        child_rng(seed, "states", sid))
        z_by_subject[sid] = z
        df = pd.DataFrame({"subject": sid, "day": np.arange(row.n_days),
                           "date": row.enrolled.normalize() + pd.to_timedelta(np.arange(row.n_days), unit="D"),
                           "treated": treated})
        for j, k in enumerate(names):
            df[k], df[f"{k}_z"] = x[:, j], z[:, j]
        daily_frames.append(df)
    daily = pd.concat(daily_frames, ignore_index=True)

    vday = visits["day"].to_numpy()
    z_session = np.vstack([z_by_subject[s][d] for s, d in zip(visits["subject"], vday)])
    for j, k in enumerate(names):
        visits[f"{k}_z"] = z_session[:, j]
    intraday = {}
    if cfg.states.intraday_sd > 0:
        corr = np.asarray(cfg.states.innovation_corr, float)
        for sid, row in zip(subj_ids, subjects.itertuples()):
            intraday[sid] = simulate_intraday(row.n_days, cfg.states.intraday_sd, cfg.states.intraday_minutes, corr,
                                              child_rng(seed, "intraday", sid))
        minute = ((visits["start"] - visits["start"].dt.normalize()) / pd.Timedelta(minutes=1)).to_numpy()
        now = np.vstack([intraday[s].at(d, m) for s, d, m in zip(visits["subject"], vday, minute)])
        for j, k in enumerate(names):
            visits[f"{k}_z_now"] = z_session[:, j] + now[:, j]

    # ---- streams -------------------------------------------------------------
    streams, wb_data, ema_frames, nonwear = [], {}, [], []
    cov = cfg.wristband.minute_coverage
    for sid, row in zip(subj_ids, subjects.itertuples()):
        z = z_by_subject[sid]
        days = (np.arange(row.n_days) if cov == "all" else
                visits.loc[visits.subject == sid, "day"].to_numpy() if cov == "sessions" else np.array([], int))
        wb = simulate_wristband(cfg.wristband, row.enrolled, z, names, days, child_rng(seed, "wristband", sid),
                                intraday.get(sid))
        wb_data[sid] = wb
        streams.append(wristband_streams(sid, wb))
        nonwear.append(wb.nonwear.assign(subject=sid))
        prompts = simulate_ema(cfg.ema, row.enrolled, z, dyns[subj_ids.index(sid)].u, names,
                               child_rng(seed, "ema", sid), intraday.get(sid))
        ema_frames.append(prompts.assign(subject=sid))
        streams.append(ema_streams(sid, prompts, cfg.ema.items))
    prompts_all = pd.concat(ema_frames, ignore_index=True)
    prompts_all = prompts_all[["subject"] + [c for c in prompts_all.columns if c != "subject"]]

    # ---- behaviour -----------------------------------------------------------
    beh_truth, trials, beh_feats, person = simulate_behaviour(
        cfg.behaviour, cfg.design.tasks, subjects, visits, z_session, names, child_rng(seed, "behaviour"))

    # ---- brain maps ----------------------------------------------------------
    order = visits["order"].to_numpy().reshape(I, S)
    weeks = visits["weeks"].to_numpy().reshape(I, S)
    u = np.vstack([d.u for d in dyns])
    R_mean = np.mean([d.R for d in dyns], axis=0)

    def z_at(lag: int) -> np.ndarray:
        return np.stack([z_by_subject[s][d - lag] for s, d in zip(visits["subject"], vday)]).reshape(I, S, K)

    families = _map_families(cfg)
    maps_truth: dict[tuple[str, str, str], MapTruth] = {}
    for modality, task, measure, fx, nodes, regions, is_matrix in families:
        maps_truth[(modality, task, measure)] = simulate_maps(
            fx, modality=modality, task=task, measure=measure, nodes=nodes, regions=regions,
            is_matrix=is_matrix, subjects=subjects, order=order, weeks=weeks, z=z_at(fx.lag_days), u=u,
            R_mean=R_mean, states=names, rng=child_rng(seed, "maps", modality, task, measure))

    sessions = session_table(visits, cfg.design.tasks, cfg.design.task_minutes)
    study_maps, map_feats = _maps_to_study(maps_truth, visits, sessions, families)

    features = pd.concat([f for f in (beh_feats, map_feats) if len(f)], ignore_index=True) \
        if len(beh_feats) or len(map_feats) else pd.DataFrame()
    channels = fnirs_channels()
    study = Study(participants=subjects[["subject", "group"]].copy(), sessions=sessions,
                  streams=pd.concat(streams, ignore_index=True), features=features, maps=study_maps,
                  meta={"simulated": True, "seed": seed, "trials": trials,
                        "fnirs_channels": channels, "eeg_channels": list(cfg.brain.eeg_channels),
                        "states": names})

    fmt = cfg.ema.date_formats
    subj_truth = subjects.copy()
    for j, k in enumerate(names):
        subj_truth[f"trait_{k}"] = [d.mu[j] for d in dyns]
        subj_truth[f"u_{k}"] = u[:, j]
    subj_truth = subj_truth.merge(person, on="subject", how="left") if len(person) else subj_truth
    for p in ("hr_base", "hr_stress", "sleep_minutes", "log_rmssd"):
        subj_truth[p] = [wb_data[s].params[p] for s in subj_ids]
    subj_truth["ema_date_format"] = [fmt[i % len(fmt)] for i in range(I)]

    w = cfg.wristband
    truth = GroundTruth(
        config=cfg, states=names, subjects=subj_truth, dynamics=dict(zip(subj_ids, dyns)), daily=daily,
        visits=visits,
        ema_items=pd.DataFrame([{"item": it.name, "state": it.state, "loading": it.loading,
                                 "between_loading": cfg.ema.between_loading_ratio * it.loading,
                                 "reverse": it.loading < 0, "scale": it.scale, "intercept": it.intercept}
                                for it in cfg.ema.items]),
        ema_prompts=prompts_all,
        ema={"compliance": cfg.ema.compliance, "mnar": cfg.ema.mnar, "mnar_state": cfg.ema.mnar_state,
             "item_skip": cfg.ema.item_skip},
        wristband={"hr_stress": w.hr_stress, "hr_stress_sd": w.hr_stress_sd, "bout_energy": w.bout_energy,
                   "sleep_need": w.sleep_need, "sleep_stress": w.sleep_stress,
                   "efficiency_stress": w.efficiency_stress, "rmssd_stress": w.rmssd_stress,
                   "circadian_amplitude": w.circadian_amplitude, "circadian_peak_hour": 16.0},
        nonwear=pd.concat(nonwear, ignore_index=True)[["subject", "start", "end"]],
        behaviour=beh_truth,
        behaviour_effects={"drift_coupling": dict(cfg.behaviour.drift_coupling),
                           "practice_per_week": cfg.behaviour.practice_per_week,
                           "intervention_drift": cfg.behaviour.intervention_drift,
                           "group_drift": dict(cfg.behaviour.group_drift),
                           "conditions": copy.deepcopy(cfg.behaviour.conditions)},
        maps=maps_truth,
        lags={"states": "VAR(1): today's state depends on yesterday's through A",
              "ema": "same-day state (lag 0), plus the within-day deviation at the response minute if intraday_sd > 0",
              "hr_steps_rmssd": "same-day state (lag 0); minute HR and steps also follow the within-day deviation",
              "sleep": "night ending on day d depends on day d-1's state (lag 1)",
              "behaviour": "session-day state (lag 0)",
              **{f"{m}/{t}/{x}": f"state {fx.lag_days} day(s) before the session"
                 for m, t, x, fx, *_ in families}})
    return SimulatedStudy(study=study, truth=truth, trials=trials, wristband=wb_data)


# Map and feature names follow the modality pipelines' conventions
# (karun.fnirs.adapter, karun.eeg.sessions), so analyses written
# against a simulated study run unchanged on one rebuilt from its raw files.
FNIRS_ACTIVATION = feature_name("HbO", "Beta", TASK_CONTRAST)        # "hbo_beta/task"
FNIRS_CONNECTIVITY = "hbo_z/connectivity"
FNIRS_CONNECTIVITY_MEAN = "hbo_mean_z/connectivity"
EEG_COHERENCE = "coh_z"                                               # Fisher-z coherence
MIN_REGION_CHANNELS = 2                                               # as fnirs.recording_features


def _map_families(cfg: StudyConfig) -> list[tuple]:
    """(modality, task, measure, effects, nodes, regions, is_matrix) for every map family."""
    b, tasks = cfg.brain, cfg.design.tasks
    out = []
    if b.fnirs:
        ch = fnirs_channels()
        nodes, regions = list(ch["label"]), list(ch["region"])
        for t in tasks:
            if t in cfg.behaviour.conditions:
                out.append(("fnirs", t, FNIRS_ACTIVATION, b.fnirs_activation, nodes, regions, False))
            out.append(("fnirs", t, FNIRS_CONNECTIVITY, b.fnirs_connectivity, nodes, regions, True))
    if b.eeg:
        nodes = list(b.eeg_channels)
        for t in tasks:
            for band in b.eeg_bands:
                fx = copy.deepcopy(b.eeg_power)
                fx.mean = b.eeg_band_means.get(band, fx.mean)
                out.append(("eeg", t, power_map_name(band), fx, nodes, nodes, False))
            for band in b.eeg_connectivity_bands:
                out.append(("eeg", t, connectivity_map_name(EEG_COHERENCE, band), b.eeg_connectivity, nodes, nodes,
                            True))
    return out


def _summaries(modality: str, measure: str, obs: np.ndarray, regions: list[str], is_matrix: bool
               ) -> dict[str, np.ndarray]:
    """The session features the modality pipeline derives from this map family, named as it names them.

    fNIRS activation: the mean over each region's channels, per hemisphere
    (``L_dlPFC``) and over both (``dlPFC``), for regions with at least
    :data:`MIN_REGION_CHANNELS` channels; fNIRS connectivity: the mean
    off-diagonal Fisher z; EEG band power: ``<band>_abs``, the channel mean of
    power in uV^2. EEG connectivity has no session feature.
    """
    if modality == "fnirs" and not is_matrix:
        lateral = pd.Series(regions)
        out = {}
        for key, members in [*lateral.groupby(lateral).groups.items(),
                             *lateral.groupby(lateral.str.split("_", n=1).str[-1]).groups.items()]:
            if key != "unassigned" and len(members) >= MIN_REGION_CHANNELS:
                out[feature_name("HbO", "Beta", TASK_CONTRAST, key)] = obs[:, list(members)].mean(axis=1)
        return dict(sorted(out.items()))
    if modality == "fnirs":
        return {FNIRS_CONNECTIVITY_MEAN: obs.mean(axis=1)}
    if not is_matrix:
        band = measure.removesuffix("_log_abs")
        return {f"{band}_abs": (10.0 ** obs).mean(axis=1)}
    return {}


def _maps_to_study(maps_truth: dict, visits: pd.DataFrame, sessions: pd.DataFrame,
                   families: list[tuple]) -> tuple[dict, pd.DataFrame]:
    """SessionMeasure lists for the Study and the summary features derived from the maps."""
    start = sessions.set_index(["subject", "session", "task"])["start"]
    region_of = {(m, t, x): list(regions) for m, t, x, _, _, regions, _ in families}
    out, feats = {}, []
    subj = visits["subject"].to_numpy()
    sess = visits["session"].to_numpy()
    order = visits["order"].to_numpy()
    for key, t in maps_truth.items():
        modality, task, measure = key
        obs = t.observed.reshape(-1, t.observed.shape[-1])
        out[key] = [SessionMeasure(subject=s, session=e, measure=t.as_map(v), task=task, order=float(o),
                                   datetime=np.datetime64(start[(s, e, task)]))
                    for s, e, o, v in zip(subj, sess, order, obs)]
        for name, val in _summaries(modality, measure, obs, region_of[key], t.is_matrix).items():
            feats.append(pd.DataFrame({"subject": subj, "session": sess, "task": task, "modality": modality,
                                       "measure": name, "value": val}))
    return out, (pd.concat(feats, ignore_index=True) if feats else pd.DataFrame())
