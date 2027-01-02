"""Within-person coupling of any session-level feature with any other.

Brain to EMA, wristband to EMA, behaviour to brain: every function here takes
feature names from a :class:`~karun.Study` and separates
within-person from between-person association. :func:`coupling` is the
person-mean-centred multilevel model; :func:`person_correlations` and
:func:`rm_correlation` the model-free within-person statistics;
:func:`lagged_coupling` asks which feature leads; :func:`phase_moderation`
whether coupling changes with phase; :func:`time_varying_coupling` whether it drifts
smoothly over the study. All pass the design gate first.
"""
from .lagged import lagged_coupling
from .phase import PhaseModeration, phase_moderation
from .time_varying import TimeVaryingCoupling, time_varying_coupling
from .within import Coupling, coupling, person_correlations, rm_correlation

__all__ = ["Coupling", "PhaseModeration", "coupling", "lagged_coupling", "person_correlations",
           "phase_moderation", "rm_correlation", "TimeVaryingCoupling",
           "time_varying_coupling"]
