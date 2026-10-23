"""Names and axes every subpackage agrees on.

Feature and map names
---------------------
A feature is addressed as ``"modality:measure"`` (``"ema:stressed"``,
``"fnirs:hbo_beta/task/dlPFC"``), the column name :meth:`Study.wide` gives it.
A bare ``"measure"`` is accepted wherever it is unambiguous. Two kinds of
argument treat the bare form differently, on purpose:

* arguments naming **one** feature (``x``, ``y``, ``source``, ``variables``)
  resolve it to exactly one ``modality:measure``, and raise when two
  modalities share the measure name (:func:`resolve_feature`);
* **filters** (``measures=`` in :meth:`Study.wide`, the intervention
  analyses and :func:`~precisionwear.dynamics.daily_table`) keep every feature
  that matches either form, since selecting both ``ema:stress`` and
  ``wristband:stress`` is a legitimate request and each result row still
  carries its modality.

Maps are keyed ``(modality, task, measure)``. The modality pipelines build
the measure names, and the simulator uses the same builders:

=========  ===========================================  ==================================
modality   map measure                                  session features derived from it
=========  ===========================================  ==================================
fnirs      ``<chromophore>_<stat>/<contrast>``          ``.../<region>`` (``L_dlPFC``,
           (``hbo_beta/task``, ``hbo_beta/2-Back-0-Back``)  ``dlPFC``)
fnirs      ``<chromophore>_z/connectivity``             ``<chromophore>_mean_z/connectivity``
eeg        ``<band>_log_abs`` (log10 uV^2 per channel)  ``<band>_abs``, ``<band>_abs_<ch>``
eeg        ``<measure>_<band>`` (``wpli_alpha``)        --
=========  ===========================================  ==================================

See :func:`precisionwear.fnirs.feature_name`,
:func:`precisionwear.eeg.power_map_name` and
:func:`precisionwear.eeg.connectivity_map_name`.

Time axis
---------
Analyses that model change take ``time``:

``"order"``
    the session's rank within the subject (``sessions.order``): sessions are
    the unit, gaps in days are ignored. The default, and the right axis when
    change is driven by exposure (practice, number of treatment sessions).
``"start"``
    elapsed time from ``sessions.start``, in days since the subject's first
    session: the right axis when sessions are irregularly spaced and change
    is a function of the calendar (development, seasonal drift). Lag-based
    analyses use whole calendar days on this axis.

:func:`precisionwear.dynamics.make_panel` builds a regular grid and also
accepts ``"day"`` for ``"start"``.
"""
from __future__ import annotations

from typing import Literal

TimeAxis = Literal["order", "start"]
TIME_AXES: tuple[str, ...] = ("order", "start")


def check_time_axis(time: str) -> str:
    """``time`` itself when it is a known axis; ValueError otherwise."""
    if time not in TIME_AXES:
        raise ValueError(f"time must be 'order' or 'start', not {time!r}.")
    return time


def feature_label(modality: str, measure: str) -> str:
    """``("ema", "stressed")`` -> ``"ema:stressed"``, the name a feature goes by in :meth:`Study.wide`."""
    return f"{modality}:{measure}"


def resolve_feature(labels, name: str) -> str:
    """The one ``modality:measure`` label among ``labels`` that ``name`` refers to.

    ``name`` is either a full label or a bare measure name; a bare name must
    belong to exactly one modality.
    """
    labels = list(labels)
    if name in labels:
        return name
    hits = [lab for lab in labels if str(lab).split(":", 1)[-1] == name]
    if len(hits) == 1:
        return hits[0]
    if hits:
        raise ValueError(f"Feature {name!r} is ambiguous: {hits}. Name it as modality:measure.")
    raise KeyError(f"No feature {name!r}; available: {sorted(map(str, labels))}.")


__all__ = ["TIME_AXES", "TimeAxis", "check_time_axis", "feature_label", "resolve_feature"]
