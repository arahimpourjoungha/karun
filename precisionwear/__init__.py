"""precisionwear: dense-sampled, multimodal, longitudinal analysis of wearable data.

Wristband biosensors, ecological momentary assessment (EMA), wearable fNIRS
(via :mod:`wnirs`) and EEG, brought onto one per-session time base and analysed
with methods built for many sessions of the same person: reliability of change
versus reliability of differences, intraindividual variability, change points,
growth curves, within-person coupling, intervention effects, person-specific
dynamics and multimodal learning.

The top level holds the data model and the entry points; everything else is
a subpackage, imported on first use so that ``import precisionwear`` stays
cheap (the learning module's deep-learning backend in particular is loaded
only when a sequence model is built)::

    import precisionwear as pw
    sim = pw.simulate_study(pw.simulate.demo_config(n_subjects=8))
    pw.available_analyses(sim.study)          # what this design supports, and why not
    pw.coupling.coupling(sim.study, "fnirs:hbo_beta/task/dlPFC", "ema:happy")

Subpackages: ``io``, ``align``, ``fnirs``, ``eeg``, ``design``,
``longitudinal``, ``coupling``, ``intervention``, ``dynamics``, ``missing``,
``ml``, ``planning``, ``simulate``. Shared conventions (feature and map names, the ``time`` axis)
are in :mod:`precisionwear.conventions`, the exception and warning bases in
:mod:`precisionwear.errors`.
"""
from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

from .core import Study
from .errors import InsufficientDataError, PrecisionwearError, PrecisionwearWarning

if TYPE_CHECKING:
    import pandas as pd

__version__ = "0.3.0"

SUBPACKAGES = ("align", "conventions", "coupling", "design", "dynamics", "eeg", "fnirs", "intervention", "io",
               "longitudinal", "missing", "ml", "planning", "simulate")
_FROM_SIMULATE = ("simulate_study", "SimulatedStudy", "StudyConfig", "demo_study", "null_study",
                  "confounded_study", "staggered_study")


def available_analyses(study: Study) -> "pd.DataFrame":
    """Every catalogued analysis, whether this study's design supports it, and why (not).

    Shortcut for :func:`precisionwear.design.available`.
    """
    from .design import available
    return available(study)


def __getattr__(name: str):
    if name in SUBPACKAGES:
        return importlib.import_module(f".{name}", __name__)
    if name in _FROM_SIMULATE:
        return getattr(importlib.import_module(".simulate", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(SUBPACKAGES) | set(_FROM_SIMULATE))


__all__ = ["InsufficientDataError", "PrecisionwearError", "PrecisionwearWarning", "Study", "available_analyses",
           *_FROM_SIMULATE, *SUBPACKAGES]
