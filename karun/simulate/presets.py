"""Ready-made study configurations for calibration, demonstration and design lessons.

Each ``*_config`` returns a :class:`StudyConfig`; the matching ``*_study``
simulates it. Keyword arguments set :class:`DesignConfig` fields
(``n_subjects``, ``n_sessions``, ...), plus ``minute_coverage`` for the
wristband and ``seed``.
"""
from __future__ import annotations

from dataclasses import fields, replace

from .config import (BehaviourConfig, BrainConfig, DesignConfig, EMAConfig, MapEffects, StateConfig,
                     StudyConfig, WristbandConfig, _connectivity, _eeg_power)
from .study import SimulatedStudy, simulate_study

_DESIGN_FIELDS = {f.name for f in fields(DesignConfig)}


def _apply(cfg: StudyConfig, kw: dict) -> StudyConfig:
    if "seed" in kw:
        cfg.seed = int(kw.pop("seed"))
    if "minute_coverage" in kw:
        cfg.wristband.minute_coverage = kw.pop("minute_coverage")
    unknown = set(kw) - _DESIGN_FIELDS
    if unknown:
        raise TypeError(f"unknown preset argument(s) {sorted(unknown)}; design fields are {sorted(_DESIGN_FIELDS)}")
    cfg.design = replace(cfg.design, **kw)
    return cfg


def _no_effects(fx: MapEffects) -> MapEffects:
    return replace(fx, group_shift={}, coupling={}, coupling_sd=0.0, trait_coupling={}, growth=0.0,
                   growth_sd=0.0, change_prob=0.0, change_size=0.0, intervention=0.0, intervention_sd=0.0)


def null_config(**kw) -> StudyConfig:
    """No effect of anything on anything: for false-positive calibration.

    Kept: the random variance components (people differ, sessions vary), the
    EMA measurement model (items still measure their state) and each state's
    autoregression -- these are properties of measurement and of a state, not
    effects between variables. Removed: group differences, cross-lagged and
    contemporaneous state relations, every wristband, behaviour and brain
    coupling, growth, change points and every intervention effect, although
    the intervention schedule (baseline then treatment phase) is present so
    that an intervention test has something to (wrongly) find.
    """
    n_sessions = kw.get("n_sessions", DesignConfig.n_sessions)
    K = len(StateConfig().names)
    states = StateConfig(group_means={}, cross_lag=tuple((0.0,) * K for _ in range(K)), cross_lag_sd=0.0,
                         innovation_corr=tuple(tuple(float(i == j) for j in range(K)) for i in range(K)))
    wb = WristbandConfig(hr_stress=0.0, hr_stress_sd=0.0, bout_energy=0.0, sleep_need=0.0, sleep_stress=0.0,
                         efficiency_stress=0.0, rmssd_stress=0.0)
    beh = BehaviourConfig(group_drift={}, drift_coupling={}, practice_per_week=0.0, intervention_drift=0.0)
    brain = BrainConfig(fnirs_activation=_no_effects(MapEffects(responsive=("dlPFC",))),
                        fnirs_connectivity=_no_effects(_connectivity()),
                        eeg_power=_no_effects(_eeg_power()), eeg_connectivity=_no_effects(_connectivity()))
    cfg = StudyConfig(design=DesignConfig(n_baseline=n_sessions // 2), states=states, wristband=wb,
                      ema=EMAConfig(mnar=0.0), behaviour=beh, brain=brain)
    return _apply(cfg, kw)


def demo_config(**kw) -> StudyConfig:
    """A rich study with every effect planted, for the worked example.

    Staggered (multiple-baseline) treatment starts between sessions 5 and 11;
    treatment raises mood and lowers stress; EMA missingness depends on stress;
    fNIRS activation couples to mood (+) and stress (-) within person but to
    the stress *trait* with the opposite sign between persons, grows slowly,
    has a step change in a quarter of subjects, differs by group, and
    responds to treatment in dlPFC only (75 % responders, one session delay,
    two-session ramp).
    """
    n_sessions = kw.get("n_sessions", DesignConfig.n_sessions)
    lo, hi = max(2, round(n_sessions * 0.3)), max(2, round(n_sessions * 0.7))
    act = MapEffects(group_shift={"patient": -0.5}, coupling={"mood": 0.3, "stress": -0.3}, coupling_sd=0.05,
                     trait_coupling={"stress": 0.4}, growth=0.05, growth_sd=0.02, change_prob=0.25,
                     change_size=1.0, change_size_sd=0.2, intervention=0.8, intervention_sd=0.2,
                     responder_rate=0.75, delay=1, ramp=2, responsive=("dlPFC",))
    conn = replace(_connectivity(), coupling={"stress": 0.05}, intervention=0.1, responsive=("dlPFC",))
    eeg = replace(_eeg_power(), coupling={"energy": 0.05}, growth=0.005, intervention=0.08)
    brain = BrainConfig(fnirs_activation=act, fnirs_connectivity=conn, eeg_power=eeg,
                        eeg_connectivity=replace(_connectivity(), coupling={"stress": 0.03}))
    cfg = StudyConfig(design=DesignConfig(stagger=(lo, hi)),
                      states=StateConfig(intervention_shift=(0.4, -0.4, 0.2, 0.0)),
                      ema=EMAConfig(mnar=-0.5), brain=brain)
    return _apply(cfg, kw)


def _time_vs_treatment(stagger: bool, intervention: float, growth: float, kw: dict) -> StudyConfig:
    cfg = null_config()
    n = kw.get("n_sessions", cfg.design.n_sessions)
    cfg.design = replace(cfg.design, n_baseline=n // 2,
                         stagger=(max(2, round(n * 0.25)), max(2, round(n * 0.75))) if stagger else None)
    cfg.brain.fnirs_activation = replace(cfg.brain.fnirs_activation, growth=growth, intervention=intervention)
    cfg.behaviour.practice_per_week = 0.01
    return _apply(cfg, kw)


def confounded_config(intervention: float = 0.0, growth: float = 0.1, **kw) -> StudyConfig:
    """Everyone switches after the same number of baseline sessions, while maps drift with time.

    With ``intervention=0`` the only change is the steady growth (per week),
    yet every post-switch session is later than every baseline session, so a
    pre/post comparison "finds" a treatment effect. Treatment and time are
    perfectly confounded and no analysis of this design can tell them apart.
    """
    return _time_vs_treatment(False, intervention, growth, kw)


def staggered_config(intervention: float = 0.0, growth: float = 0.1, **kw) -> StudyConfig:
    """The same effects with switch sessions spread over the middle half of the study.

    Because subjects are treated at different times, time and phase are no
    longer collinear and a model with both separates them.
    """
    return _time_vs_treatment(True, intervention, growth, kw)


def null_study(**kw) -> SimulatedStudy:
    return simulate_study(null_config(**kw))


def demo_study(**kw) -> SimulatedStudy:
    return simulate_study(demo_config(**kw))


def confounded_study(intervention: float = 0.0, growth: float = 0.1, **kw) -> SimulatedStudy:
    return simulate_study(confounded_config(intervention, growth, **kw))


def staggered_study(intervention: float = 0.0, growth: float = 0.1, **kw) -> SimulatedStudy:
    return simulate_study(staggered_config(intervention, growth, **kw))
