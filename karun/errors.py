"""The exception and warning hierarchy shared by every subpackage.

Every exception karun raises on purpose derives from
:class:`KarunError`, and every warning it issues from
:class:`KarunWarning`, so a pipeline can catch or filter the package's
own conditions without swallowing unrelated ones::

    warnings.simplefilter("error", KarunWarning)   # fail on any of ours
    try:
        coupling(study, "fnirs:x", "ema:y")
    except DesignError as e:                               # a refusal, with the reason
        print(e)

The classes keep their names and modules (``karun.design.DesignError``,
``karun.dynamics.UnstableVARWarning``, ...); only their bases are shared.
Exceptions that report bad input also derive from :class:`ValueError`, as they
did before, so existing ``except ValueError`` code still catches them.

The three families:

refusals
    :class:`~karun.design.DesignError` (the design cannot support the
    analysis) and its subclass
    :class:`~karun.intervention.UnidentifiedEffectError` (the effect is
    not identified, e.g. treatment and time perfectly confounded). Raised
    before anything is computed; ``override=True`` on gated analyses turns
    the design gate's refusal into a
    :class:`~karun.design.DesignOverrideWarning`.
too little data
    :class:`InsufficientDataError`: the design is fine but this data set is
    too small or too gappy for the estimate (too few clean EEG epochs, too
    few lagged pairs for a VAR). The EEG and dynamics versions subclass it.
input problems
    :class:`~karun.core.SchemaError`, reader, format and direction
    errors.
"""
from __future__ import annotations


class KarunError(Exception):
    """Base class of every exception karun raises deliberately."""


class KarunWarning(UserWarning):
    """Base class of every warning karun issues."""


class InsufficientDataError(KarunError, ValueError):
    """The analysis is defined for this design, but the data are too few to estimate it."""


class MissingExtraError(KarunError, ImportError):
    """An optional dependency is not installed; the message names the extra that provides it."""


def require_extra(module: str, extra: str, what: str) -> None:
    """Raise :class:`MissingExtraError` unless ``module`` can be imported.

    ``what`` names the feature that needs it, e.g. ``"penalty='lasso'"``.
    """
    import importlib.util
    if importlib.util.find_spec(module) is None:
        raise MissingExtraError(f"{what} needs the optional package {module!r}; "
                                f"install it with: pip install \"karun[{extra}]\"")


__all__ = ["InsufficientDataError", "KarunError", "KarunWarning", "MissingExtraError", "require_extra"]
