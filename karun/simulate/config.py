"""Configuration of a simulated study: the design and every effect size.

All couplings to latent states are expressed per *within-person standard
deviation* of the state (``z``), and couplings to trait levels per
*between-person standard deviation* of the trait (``u``), so that a
coefficient means the same thing whatever the state's raw scale and whatever
dynamics a subject happened to draw. See :mod:`karun.simulate` for the
equations.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

STATES = ("mood", "stress", "energy", "sleep_need")


@dataclass
class DesignConfig:
    """Who is measured, when, and when treatment starts.

    Parameters
    ----------
    n_subjects : int
    groups : dict
        Group name -> proportion of subjects; counts are rounded and the
        remainder goes to the last group. Subjects are assigned in order.
    n_sessions : int
        Brain/behaviour sessions per subject (the scheduled measurement occasions).
    gap_days_mean, gap_days_min : float, int
        Days between consecutive sessions are ``gap_days_min`` plus a gamma
        (shape 2) variable, rounded, so spacing is irregular as in practice.
    tasks : tuple of str
        Tasks run in every session, in this order. Brain Games paradigm names
        (``NBack``, ``Flanker``, ``GoNogo``, ``Rest``) can also be written as
        tablet recordings.
    task_minutes : float
        Scheduled length of each task block in the sessions table.
    session_hours : (float, float)
        Session start hour is uniform in this range.
    start_date : str
        Calendar date of the first enrolment.
    enrolment_spread_days : int
        Subjects start up to this many days after ``start_date``.
    lead_in_days : int
        Days of wristband and EMA data before the first session.
    n_baseline : int or None
        Baseline sessions before treatment in the synchronous design: every
        treated subject switches at session ``n_baseline + 1``. ``None`` means
        no intervention at all (every session is ``baseline``).
    stagger : (int, int) or None
        Multiple-baseline design: switch sessions are spread evenly over this
        inclusive range (1-based first treatment session) and assigned to
        subjects at random. Overrides ``n_baseline``. Staggering is what lets
        treatment be separated from time; with a common switch session the two
        are perfectly confounded.
    treated_groups : tuple of str or None
        Groups that receive the intervention; ``None`` means all.
    """
    n_subjects: int = 12
    groups: dict[str, float] = field(default_factory=lambda: {"control": 0.5, "patient": 0.5})
    n_sessions: int = 16
    gap_days_mean: float = 3.0
    gap_days_min: int = 1
    tasks: tuple[str, ...] = ("NBack", "Flanker", "Rest")
    task_minutes: float = 8.0
    session_hours: tuple[float, float] = (9.0, 17.0)
    start_date: str = "2026-01-05"
    enrolment_spread_days: int = 14
    lead_in_days: int = 7
    n_baseline: int | None = 6
    stagger: tuple[int, int] | None = None
    treated_groups: tuple[str, ...] | None = None


@dataclass
class StateConfig:
    """Person-specific VAR(1) dynamics of the latent daily states.

    ``cross_lag[i][j]`` is the population effect of state ``j`` yesterday on
    state ``i`` today (off-diagonal only; the diagonal is ``autoregression``).
    ``innovation_corr`` is the population correlation of the daily shocks.
    ``intervention_shift`` moves each state's mean, in within-person SDs, from
    the first treated day on.

    ``intraday_sd`` adds a within-day component: an Ornstein-Uhlenbeck process
    with time constant ``intraday_minutes``, in units of the state's daily
    within-person SD, with shocks correlated as ``innovation_corr``. Minute
    heart rate, step bouts and EMA responses then follow the state at that
    minute; nightly measures, behaviour and brain maps keep following the
    day's state. The default 0 holds each state constant over a day (and
    draws nothing, so studies are unchanged).
    """
    names: tuple[str, ...] = STATES
    group_means: dict[str, tuple[float, ...]] = field(
        default_factory=lambda: {"patient": (-0.5, 0.5, -0.3, 0.3)})
    trait_sd: float = 1.0
    autoregression: float = 0.4
    autoregression_sd: float = 0.1
    cross_lag: tuple[tuple[float, ...], ...] = (
        (0.0, -0.15, 0.10, 0.0),
        (0.0, 0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0, -0.20),
        (0.0, 0.10, 0.0, 0.0),
    )
    cross_lag_sd: float = 0.05
    innovation_sd: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0)
    innovation_corr: tuple[tuple[float, ...], ...] = (
        (1.0, -0.4, 0.3, 0.0),
        (-0.4, 1.0, -0.2, 0.1),
        (0.3, -0.2, 1.0, -0.3),
        (0.0, 0.1, -0.3, 1.0),
    )
    intervention_shift: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0)
    intraday_sd: float = 0.0
    intraday_minutes: float = 90.0


@dataclass
class WristbandConfig:
    """Minute heart rate and steps, nightly sleep and daily RMSSD.

    ``minute_coverage`` controls how much minute-level data is generated:
    ``"sessions"`` (the days with a session, enough for session alignment and
    fast), ``"all"`` (every study day) or ``"none"``. Nightly and daily measures
    always cover every day.
    """
    minute_coverage: Literal["sessions", "all", "none"] = "sessions"
    hr_base: float = 68.0
    hr_base_sd: float = 7.0
    hr_stress: float = 2.5              # bpm per within-person SD of stress
    hr_stress_sd: float = 0.8
    circadian_amplitude: float = 6.0    # bpm, peak at 16:00
    sleep_hr_drop: float = 10.0
    step_hr: float = 0.15               # bpm per step/min (smoothed)
    hr_noise_sd: float = 3.0
    hr_noise_ar: float = 0.8
    bout_rate: float = 1.0              # walking bouts per waking hour
    bout_energy: float = 0.3            # log-rate change per SD of energy
    bout_minutes: float = 10.0
    cadence: float = 100.0              # steps/min in a bout
    nonwear_prob: float = 0.25          # probability of one non-wear gap per day
    nonwear_minutes: tuple[int, int] = (30, 240)
    nonwear_day_prob: float = 0.03      # whole day off the wrist
    sleep_minutes: float = 420.0
    sleep_minutes_sd: float = 30.0
    sleep_need: float = 25.0            # min per SD of yesterday's sleep need
    sleep_stress: float = -15.0         # min per SD of yesterday's stress
    sleep_noise_sd: float = 30.0
    efficiency: float = 0.90
    efficiency_stress: float = -0.02
    efficiency_noise_sd: float = 0.02
    rmssd: float = 45.0                 # ms
    rmssd_log_sd: float = 0.3
    rmssd_stress: float = -0.08         # log-ms per SD of stress
    rmssd_noise_sd: float = 0.10


@dataclass
class EMAItem:
    """One EMA item: ``loading`` < 0 makes it reverse-keyed."""
    name: str
    state: str
    loading: float
    scale: int = 7
    intercept: float = 0.0


def default_items() -> tuple[EMAItem, ...]:
    return (EMAItem("happy", "mood", 0.8), EMAItem("sad", "mood", -0.7),
            EMAItem("stressed", "stress", 0.8), EMAItem("relaxed", "stress", -0.6),
            EMAItem("energetic", "energy", 0.75, scale=5), EMAItem("tired", "sleep_need", 0.6, scale=5))


@dataclass
class EMAConfig:
    """Prompting, compliance and the item measurement model.

    ``mnar`` is the change in log-odds of answering a prompt per within-person
    SD of ``mnar_state`` (negative: people skip prompts when that state is
    high). ``0`` gives missingness completely at random.
    ``date_formats`` are cycled over subjects in the raw export, as happens when
    devices or study sites differ in locale.
    """
    items: tuple[EMAItem, ...] = field(default_factory=default_items)
    prompts_per_day: int = 5
    window_hours: tuple[float, float] = (9.0, 21.0)
    compliance: float = 0.8
    mnar: float = 0.0
    mnar_state: str = "stress"
    item_skip: float = 0.02
    between_loading_ratio: float = 1.0
    max_delay_minutes: int = 15
    date_formats: tuple[str, ...] = ("%Y-%m-%d", "%m/%d/%Y", "%d.%m.%Y")


def default_conditions() -> dict[str, dict[str, float]]:
    return {"NBack": {"0-Back": 0.0, "1-Back": -0.04, "2-Back": -0.08},
            "Flanker": {"congruent": 0.0, "incongruent": -0.05},
            "GoNogo": {"Go": 0.0, "NoGo": -0.05}}


@dataclass
class BehaviourConfig:
    """Diffusion-model task performance.

    Drift ``v``, boundary ``a`` and non-decision time ``ter`` follow the EZ
    convention (``s = 0.1``). ``conditions`` gives each task's conditions and
    their drift offsets; tasks not listed (e.g. ``Rest``) have no behaviour.
    """
    conditions: dict[str, dict[str, float]] = field(default_factory=default_conditions)
    trials_per_condition: int = 40
    block_trials: int = 10
    isi: float = 2.0
    stimulus_duration: float = 1.5
    rest_between_blocks: float = 15.0
    drift: float = 0.25
    drift_sd: float = 0.04
    group_drift: dict[str, float] = field(default_factory=lambda: {"patient": -0.04})
    boundary: float = 0.12
    boundary_sd: float = 0.015
    ter: float = 0.35
    ter_sd: float = 0.04
    session_drift_sd: float = 0.015
    session_boundary_sd: float = 0.004
    session_ter_sd: float = 0.01
    drift_coupling: dict[str, float] = field(default_factory=lambda: {"energy": 0.015, "stress": -0.015})
    practice_per_week: float = 0.005
    intervention_drift: float = 0.03
    s: float = 0.1
    dt: float = 0.001
    max_rt: float = 3.0


@dataclass
class MapEffects:
    """Generative parameters of one family of session maps.

    The variance components are those of the G-theory model
    ``y = mu + p + ps + c + pc + e`` (see :func:`karun.simulate.simulate_study`);
    every other effect is added on top and reported separately.

    Parameters
    ----------
    var_person, var_person_session, var_channel, var_person_channel, var_error : float
        Random person level, person x session level, element (channel/pair)
        pattern, person x element fingerprint, and residual noise.
    mean : float
        Grand mean.
    group_shift : dict
        Group -> additive shift on every element.
    coupling : dict
        State -> within-person coupling, map units per within-person SD of the
        state, applied through the spatial loading pattern ``w`` (mean 1).
    coupling_sd : float
        Between-person SD of each coupling coefficient.
    coupling_spatial_sd : float
        SD of the loading pattern ``w`` around 1.
    trait_coupling : dict
        State -> between-person coupling, per between-person SD of the trait.
        Set it unlike ``coupling`` to make within- and between-person effects differ.
    lag_days : int
        The map couples to the state this many days before the session.
    growth, growth_sd : float
        Linear change per week since the first session (all elements).
    change_prob, change_size, change_size_sd : float
        Fraction of subjects with a step change, and its size (all elements).
    change_window : (float, float)
        The change session is uniform over this fraction of the session range.
    intervention, intervention_sd, responder_rate : float
        Treatment effect on responsive elements of treated responders.
    delay, ramp : int
        Sessions after the switch before the effect starts, and sessions it
        takes to reach full size (0 = a step).
    responsive : float or tuple of str
        Fraction of elements chosen at random, or element labels / region
        names (with or without hemisphere prefix). For connectivity, a pair is
        responsive when both of its nodes are.
    """
    var_person: float = 0.5
    var_person_session: float = 0.25
    var_channel: float = 1.0
    var_person_channel: float = 0.5
    var_error: float = 1.0
    mean: float = 0.0
    group_shift: dict[str, float] = field(default_factory=dict)
    coupling: dict[str, float] = field(default_factory=dict)
    coupling_sd: float = 0.0
    coupling_spatial_sd: float = 0.5
    trait_coupling: dict[str, float] = field(default_factory=dict)
    lag_days: int = 0
    growth: float = 0.0
    growth_sd: float = 0.0
    change_prob: float = 0.0
    change_size: float = 0.0
    change_size_sd: float = 0.0
    change_window: tuple[float, float] = (0.3, 0.7)
    intervention: float = 0.0
    intervention_sd: float = 0.0
    responder_rate: float = 1.0
    delay: int = 0
    ramp: int = 0
    responsive: float | tuple[str, ...] = 0.25


def _eeg_power() -> MapEffects:
    return MapEffects(var_person=0.02, var_person_session=0.01, var_channel=0.03,
                      var_person_channel=0.02, var_error=0.02, mean=1.0,
                      responsive=("Fp1", "Fp2"))


def _connectivity() -> MapEffects:
    return MapEffects(var_person=0.005, var_person_session=0.005, var_channel=0.02,
                      var_person_channel=0.01, var_error=0.04, mean=0.3, coupling_spatial_sd=0.5)


@dataclass
class BrainConfig:
    """Which brain maps exist and how each family is generated.

    fNIRS activation (``hbo_beta/task``, per long channel) exists for tasks with
    behaviour; fNIRS connectivity (``hbo_z/connectivity``) and EEG band power
    (``<band>_log_abs``, log10 uV^2 per channel) and coherence (``coh_z_<band>``)
    for every task. The names are those :mod:`karun.fnirs` and
    :func:`karun.eeg.eeg_study` give the maps they compute from raw
    recordings.
    Connectivity values are Fisher-z, so the additive model holds without
    squashing.
    """
    fnirs: bool = True
    eeg: bool = True
    fnirs_activation: MapEffects = field(default_factory=lambda: MapEffects(responsive=("dlPFC",)))
    fnirs_connectivity: MapEffects = field(default_factory=_connectivity)
    eeg_power: MapEffects = field(default_factory=_eeg_power)
    eeg_connectivity: MapEffects = field(default_factory=_connectivity)
    eeg_channels: tuple[str, ...] = ("Fp1", "Fp2", "C3", "C4", "P7", "P8", "O1", "O2")
    eeg_bands: tuple[str, ...] = ("theta", "alpha", "beta")
    eeg_band_means: dict[str, float] = field(default_factory=lambda: {"theta": 1.0, "alpha": 1.2, "beta": 0.6})
    eeg_connectivity_bands: tuple[str, ...] = ("alpha",)


@dataclass
class StudyConfig:
    """Everything :func:`~karun.simulate.simulate_study` needs."""
    design: DesignConfig = field(default_factory=DesignConfig)
    states: StateConfig = field(default_factory=StateConfig)
    wristband: WristbandConfig = field(default_factory=WristbandConfig)
    ema: EMAConfig = field(default_factory=EMAConfig)
    behaviour: BehaviourConfig = field(default_factory=BehaviourConfig)
    brain: BrainConfig = field(default_factory=BrainConfig)
    seed: int = 0
