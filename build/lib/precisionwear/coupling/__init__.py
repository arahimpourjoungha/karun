"""Within-person coupling of any session-level feature with any other.

Brain to EMA, wristband to EMA, behaviour to brain: every function here takes
feature names from a :class:`~precisionwear.Study` and separates
within-person from between-person association. :func:`coupling` is the
person-mean-centred multilevel model; :func:`person_correlations` and
:func:`rm_correlation` the model-free within-person statistics;
:func:`lagged_coupling` asks which feature leads; :func:`phase_moderation`
whether coupling changes with phase. All pass the design gate first.
"""
from .lagged import lagged_coupling
from .phase import PhaseModeration, phase_moderation
from .within import Coupling, coupling, person_correlations, rm_correlation

__all__ = ["Coupling", "PhaseModeration", "coupling", "lagged_coupling", "person_correlations",
           "phase_moderation", "rm_correlation"]
