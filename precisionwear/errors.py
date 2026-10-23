"""The exception and warning hierarchy shared by every subpackage.

Every exception precisionwear raises on purpose derives from
:class:`PrecisionwearError`, and every warning it issues from
:class:`PrecisionwearWarning`, so a pipeline can catch or filter the package's
own conditions without swallowing unrelated ones::

    warnings.simplefilter("error", PrecisionwearWarning)   # fail on any of ours
    try:
        coupling(study, "fnirs:x", "ema:y")
    except DesignError as e:                               # a refusal, with the reason
        print(e)

The classes keep their names and modules (``precisionwear.design.DesignError``,
``precisionwear.dynamics.UnstableVARWarning``, ...); only their bases are shared.
Exceptions that report bad input also derive from :class:`ValueError`, as they
did before, so existing ``except ValueError`` code still catches them.

The three families:

refusals
    :class:`~precisionwear.design.DesignError` (the design cannot support the
    analysis) and its subclass
    :class:`~precisionwear.intervention.UnidentifiedEffectError` (the effect is
    not identified, e.g. treatment and time perfectly confounded). Raised
    before anything is computed; ``override=True`` on gated analyses turns
    the design gate's refusal into a
    :class:`~precisionwear.design.DesignOverrideWarning`.
too little data
    :class:`InsufficientDataError`: the design is fine but this data set is
    too small or too gappy for the estimate (too few clean EEG epochs, too
    few lagged pairs for a VAR). The EEG and dynamics versions subclass it.
input problems
    :class:`~precisionwear.core.SchemaError`, reader, format and direction
    errors.
"""
from __future__ import annotations


class PrecisionwearError(Exception):
    """Base class of every exception precisionwear raises deliberately."""


class PrecisionwearWarning(UserWarning):
    """Base class of every warning precisionwear issues."""


class InsufficientDataError(PrecisionwearError, ValueError):
    """The analysis is defined for this design, but the data are too few to estimate it."""


__all__ = ["InsufficientDataError", "PrecisionwearError", "PrecisionwearWarning"]
