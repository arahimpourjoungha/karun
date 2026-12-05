"""What to plant (:class:`Scenario`) and how to measure it (:class:`Design`).

Effect sizes are given in *within-person standard deviations* of the outcome
feature (the fNIRS activation of one region, ``hbo_beta/task/<region>``):
the session-to-session SD a person's region mean would have if nothing but
measurement noise and occasion-level fluctuation moved it,

    unit = sqrt(var_person_session + var_error / n_region_channels).

This is the scale on which a dense-sampling study measures change, and the
one :func:`~precisionwear.intervention.multilevel_phase_effect` reports as
``effect_sd``. It is *not* a between-person (Cohen's d) scale: a 0.5-unit
within-person effect is small next to the differences between people
(``var_person`` and ``var_person_channel`` do not enter the unit).

A :class:`Design` is one cell of a design grid: people, sessions, how the
treatment switch is scheduled, arms and missing data. :func:`design_grid`
expands lists of values into every combination.
"""
from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass, field, fields, replace
from functools import lru_cache
from typing import Literal

import numpy as np
import pandas as pd

from ..simulate import MapEffects, fnirs_channels

Schedule = Literal["staggered", "blocked", "none"]
DriftShape = Literal["linear", "saturating"]
VARIANCE_FIELDS = ("var_person", "var_person_session", "var_channel", "var_person_channel", "var_error")


@lru_cache(maxsize=1)
def _regions() -> pd.Series:
    return fnirs_channels()["region"]


@dataclass(frozen=True)
class Scenario:
    """Effects planted in every simulated study, in within-person SD units of the outcome region.

    Parameters
    ----------
    treatment : float
        Step in the region's activation from the first treatment session on
        (responsive channels only: those of ``region``).
    treatment_sd : float
        Between-person SD of the treatment effect among responders.
    responder_rate : float
        Share of treated people who respond at all; the population mean effect
        is ``treatment * responder_rate``.
    delay, ramp : int
        Sessions after the switch before the effect starts, and sessions to
        reach full size (both 0: an immediate step).
    drift : float
        Change over time common to every channel and phase. ``drift_shape=
        "linear"``: SD units per week (the simulator's ``growth``).
        ``"saturating"``: the asymptote of ``drift * (1 - exp(-weeks / drift_tau))``,
        a practice or habituation curve that flattens -- the shape a linear
        time covariate cannot absorb.
    drift_sd : float
        Between-person SD of the drift (person-specific rates).
    drift_tau : float
        Time constant of the saturating drift, in weeks.
    coupling : float
        Within-person coupling of the region to the latent mood state, in SD
        units of the region per within-person SD of mood (correlation
        ``coupling / sqrt(1 + coupling^2)``).
    coupling_sd : float
        Between-person SD of the coupling.
    change_size, change_prob : float
        A step change at a random session in the middle 30-70 % of a person's
        series (independent of treatment), its size and the share of people
        who have one.
    ema_loading : float
        Within-person correlation of one EMA response with mood: the EMA
        predictor of the coupling analysis is the mean of the prompts answered
        on the session day.
    prompts_per_day : int
    variance : dict
        Overrides of the :class:`~precisionwear.simulate.MapEffects` variance
        components (``var_person``, ``var_person_session``, ``var_channel``,
        ``var_person_channel``, ``var_error``), in map units. They set the
        unit, R_c and how identifiable people are.
    region : str
        Region whose channels carry the treatment effect and whose mean is the
        outcome feature.
    task : str
    """
    treatment: float = 0.0
    treatment_sd: float = 0.0
    responder_rate: float = 1.0
    delay: int = 0
    ramp: int = 0
    drift: float = 0.0
    drift_sd: float = 0.0
    drift_shape: DriftShape = "linear"
    drift_tau: float = 2.0
    coupling: float = 0.0
    coupling_sd: float = 0.0
    change_size: float = 0.0
    change_prob: float = 1.0
    ema_loading: float = 0.8
    prompts_per_day: int = 5
    variance: dict = field(default_factory=dict)
    region: str = "dlPFC"
    task: str = "NBack"

    def __post_init__(self) -> None:
        unknown = set(self.variance) - set(VARIANCE_FIELDS)
        if unknown:
            raise ValueError(f"variance keys must be among {VARIANCE_FIELDS}, not {sorted(unknown)}.")
        if self.drift_shape not in ("linear", "saturating"):
            raise ValueError(f"drift_shape must be 'linear' or 'saturating', not {self.drift_shape!r}.")
        if not 0 <= self.responder_rate <= 1 or not 0 <= self.change_prob <= 1:
            raise ValueError("responder_rate and change_prob are proportions.")
        if not 0 < abs(self.ema_loading) <= 1:
            raise ValueError("ema_loading is a correlation and must be non-zero.")

    def with_(self, **kw) -> "Scenario":
        return replace(self, **kw)

    @property
    def feature(self) -> str:
        """The outcome feature's measure name."""
        return f"hbo_beta/task/{self.region}"

    def components(self) -> dict[str, float]:
        base = MapEffects()
        return {k: float(self.variance.get(k, getattr(base, k))) for k in VARIANCE_FIELDS}

    def n_region_channels(self) -> int:
        reg = _regions()
        n = int(((reg == self.region) | (reg.str.split("_", n=1).str[-1] == self.region)).sum())
        if n < 2:
            raise ValueError(f"region {self.region!r} has {n} channel(s); the outcome feature needs at least 2.")
        return n

    def unit(self) -> float:
        """Within-person SD of the region mean with no planted effect (map units per scenario unit)."""
        v = self.components()
        return float(np.sqrt(v["var_person_session"] + v["var_error"] / self.n_region_channels()))


@dataclass(frozen=True)
class Design:
    """One design cell.

    Parameters
    ----------
    n_subjects, n_sessions : int
    schedule : {'staggered', 'blocked', 'none'}
        ``blocked``: every treated person switches at the same session (the
        middle of ``switch_window``); ``staggered``: switch sessions spread
        evenly over ``switch_window`` (a multiple-baseline design); ``none``:
        no intervention (observational designs for coupling, reliability).
    switch_window : (float, float)
        Range of first-treatment sessions as fractions of ``n_sessions``; it
        sets how many sessions each phase gets.
    n_arms : {1, 2}
        2 adds an untreated arm (half the people, never switching).
    missing : float
        Share of sessions lost completely at random (after scheduling).
    compliance : float
        Probability that one EMA prompt is answered.
    gap_days : float
        Mean days between sessions (irregular, as in the simulator).
    """
    n_subjects: int = 20
    n_sessions: int = 20
    schedule: Schedule = "staggered"
    switch_window: tuple[float, float] = (0.3, 0.7)
    n_arms: int = 1
    missing: float = 0.0
    compliance: float = 0.8
    gap_days: float = 3.0

    def __post_init__(self) -> None:
        if self.schedule not in ("staggered", "blocked", "none"):
            raise ValueError(f"schedule must be 'staggered', 'blocked' or 'none', not {self.schedule!r}.")
        if self.n_arms not in (1, 2):
            raise ValueError("n_arms must be 1 or 2.")
        if not 0 <= self.missing < 1 or not 0 < self.compliance <= 1:
            raise ValueError("missing must be in [0, 1) and compliance in (0, 1].")
        if self.n_subjects < 1 or self.n_sessions < 4:
            raise ValueError("a design needs at least one subject and four sessions.")
        lo, hi = self.switch_window
        if not 0 < lo <= hi < 1:
            raise ValueError("switch_window must be fractions with 0 < lo <= hi < 1.")

    def switch_range(self) -> tuple[int, int]:
        """First treatment sessions (1-based) at the two ends of the window, kept within 2..n_sessions."""
        S = self.n_sessions
        lo, hi = (int(np.clip(round(f * S) + 1, 2, S)) for f in self.switch_window)
        return lo, hi

    def n_baseline(self) -> int:
        """Baseline sessions in the blocked design."""
        lo, hi = self.switch_range()
        return int(round((lo + hi) / 2)) - 1

    def key(self) -> dict:
        d = asdict(self)
        d["switch_window"] = f"{self.switch_window[0]:g}-{self.switch_window[1]:g}"
        return d


DESIGN_COLUMNS = [f.name for f in fields(Design)]


def design_grid(**values) -> list[Design]:
    """Every combination of the given :class:`Design` fields (scalars or lists).

    >>> len(design_grid(n_subjects=[10, 20], n_sessions=[10, 20, 30], schedule="staggered"))
    6
    """
    unknown = set(values) - set(DESIGN_COLUMNS)
    if unknown:
        raise TypeError(f"unknown design field(s) {sorted(unknown)}; fields are {DESIGN_COLUMNS}.")
    keys = list(values)
    lists = [v if isinstance(v, (list, np.ndarray, range)) else [v] for v in values.values()]
    return [Design(**dict(zip(keys, combo))) for combo in itertools.product(*lists)]
