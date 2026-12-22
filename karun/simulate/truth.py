"""The ground truth a simulated study was generated from."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import StudyConfig
from .maps import MapTruth
from .states import Dynamics


@dataclass
class GroundTruth:
    """Every planted parameter, per subject where it varies by subject.

    Attributes
    ----------
    config : StudyConfig
        The configuration (with the seed actually used).
    states : tuple of str
        Latent state names, the order of every state vector and matrix below.
    subjects : DataFrame
        One row per subject: group, enrolled, switch_session (first treatment
        session, NA if untreated), treatment_start_day, ``trait_<state>`` (raw
        trait mean), ``u_<state>`` (trait in between-person SD units),
        behaviour person levels ``v``/``a``/``ter``, wristband parameters
        (``hr_base``, ``hr_stress``, ``sleep_minutes``, ``log_rmssd``) and the
        EMA export's ``ema_date_format``.
    dynamics : dict
        subject -> :class:`~karun.simulate.states.Dynamics` (VAR matrix
        ``A``, innovation covariance ``Q``, stationary covariance ``Sigma``).
    daily : DataFrame
        subject, day, date, treated, each state in raw units and ``<state>_z``
        (within-person standardised deviation from the trait mean).
    visits : DataFrame
        One row per subject x session: order, day, date, start, phase,
        treated, weeks since first session and ``<state>_z`` on the session day;
        with ``StateConfig.intraday_sd > 0`` also ``<state>_z_now``, the state
        at the session's start (day's state plus the within-day deviation).
    ema_items : DataFrame
        item, state, loading (within-person correlation of the latent
        response with the state), between_loading, reverse, scale, intercept.
    ema_prompts : DataFrame
        Every prompt including unanswered ones (subject, day, prompt, answered,
        response, items) -- the complete data before missingness.
    ema : dict
        compliance, mnar (log-odds per SD of ``mnar_state``), mnar_state, item_skip.
    wristband : dict
        Population coefficients (per within-person SD of the state).
    nonwear : DataFrame
        subject, start, end of every non-wear interval.
    behaviour : DataFrame
        subject, session, task, condition, v, a, ter per session.
    behaviour_effects : dict
        drift_coupling, practice_per_week, intervention_drift, condition offsets.
    maps : dict
        ``(modality, task, measure)`` -> :class:`~karun.simulate.maps.MapTruth`.
    lags : dict
        Which day's state drives each output.
    """
    config: StudyConfig
    states: tuple[str, ...]
    subjects: pd.DataFrame
    dynamics: dict[str, Dynamics]
    daily: pd.DataFrame
    visits: pd.DataFrame
    ema_items: pd.DataFrame
    ema_prompts: pd.DataFrame
    ema: dict
    wristband: dict
    nonwear: pd.DataFrame
    behaviour: pd.DataFrame
    behaviour_effects: dict
    maps: dict[tuple[str, str, str], MapTruth] = field(default_factory=dict)
    lags: dict[str, str] = field(default_factory=dict)

    def var_matrix(self, subject: str) -> np.ndarray:
        """The subject's VAR(1) matrix (row today, column yesterday)."""
        return self.dynamics[str(subject)].A

    def map_truth(self, modality: str, task: str, measure: str) -> MapTruth:
        try:
            return self.maps[(modality, task, measure)]
        except KeyError:
            raise KeyError(f"no planted maps for {(modality, task, measure)}; have {sorted(self.maps)}") from None

    def responsive(self, modality: str, task: str, measure: str) -> list[str]:
        """Labels of the elements that carry the intervention effect."""
        t = self.map_truth(modality, task, measure)
        return [e for e, r in zip(t.elements, t.responsive) if r]

    def variance_components(self, which: str = "realised") -> pd.DataFrame:
        """One row per map family: the five G-theory components and Rc / R1F at k = 1 and all elements."""
        rows = []
        for key, t in sorted(self.maps.items()):
            row = dict(zip(("modality", "task", "measure"), key))
            row.update(t.variance[which].to_dict())
            row.update(t.reliability.loc[which].to_dict())
            rows.append(row)
        return pd.DataFrame(rows)
