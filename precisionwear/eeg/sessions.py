"""From EEG recordings to a :class:`~precisionwear.Study`.

This is the bridge between the EEG pipeline and the dense-sampling analyses.
Spectral features become one row per subject x session x measure in
``Study.features``; per-channel band power and connectivity matrices become
:class:`wnirs.analysis.SessionMeasure` lists in ``Study.maps``. The
reliability curve, fingerprinting and G-theory in :mod:`wnirs.analysis` take
those lists as they are, so they run on EEG exactly as on fNIRS.

Map names (built by :func:`power_map_name` and :func:`connectivity_map_name`,
and used by :func:`precisionwear.simulate.simulate_study` as well):

``("eeg", task, "<band>_log_abs")``
    log10 absolute band power per channel (uV^2), the map of the
    ``<band>_abs`` feature; logs because band power is right-skewed and its
    session-to-session variation multiplicative.
``("eeg", task, "<measure>_<band>")``
    a channel x channel connectivity matrix (``wpli_alpha``); the band is
    always the last ``_`` part.

Which measure to assess
-----------------------
Band power is the most reliable thing EEG produces; if a dataset cannot
recover a stable alpha topography, the recording is the problem. Connectomes
are harder and need far more data per session. And for connectomes the
measure choice decides what fingerprinting means: with a zero-lag measure
(coherence, PLV, AEC) a high identification accuracy is expected from head
geometry alone. The default measures here are the robust ones.
"""
from __future__ import annotations

import warnings
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from wnirs.analysis import SessionMeasure

from ..core import Study
from ..errors import PrecisionwearWarning
from .connectivity import MEASURES, VolumeConductionWarning, connectivity_set
from .features import BANDS, InsufficientDataError, spectral_features
from .preprocess import preprocess
from .recording import EEGRecording


class SkippedRecordingWarning(PrecisionwearWarning):
    """A recording produced no usable estimate and was left out."""


def power_map_name(band: str) -> str:
    """``"alpha"`` -> ``"alpha_log_abs"``: the per-channel log10 band-power map."""
    return f"{band}_log_abs"


def connectivity_map_name(measure: str, band: str) -> str:
    """``("wpli", "alpha")`` -> ``"wpli_alpha"``."""
    return f"{measure}_{band}"


def _ready(rec: EEGRecording, preprocess_kw: Mapping | None) -> EEGRecording:
    # filtering twice is not idempotent, so already-preprocessed input is used as is
    return rec if rec.is_preprocessed else preprocess(rec, **(preprocess_kw or {}))


def _order(rec: EEGRecording) -> float:
    o = rec.meta.get("order")
    if o is not None:
        return float(o)
    try:
        return float(rec.session)
    except ValueError:
        return np.nan


def eeg_study(recordings: Sequence[EEGRecording], *, measures: Iterable[str] = ("wpli", "imcoh"),
              bands: Iterable[str] = ("alpha",), band_table: Mapping[str, tuple[float, float]] = BANDS,
              preprocess_kw: Mapping | None = None, per_channel: bool = True, power_maps: bool = True,
              feature_kw: Mapping | None = None, connectivity_kw: Mapping | None = None,
              study: Study | None = None) -> Study:
    """Spectral features and connectivity maps for every recording, in a Study.

    Parameters
    ----------
    recordings : sequence of EEGRecording
        Raw or preprocessed; each must carry ``subject`` and ``session``.
        Raw recordings are preprocessed with ``preprocess_kw``.
    measures, bands : connectivity measures (keys of
        :data:`~precisionwear.eeg.connectivity.MEASURES`) and band names.
        Pass ``measures=()`` for features only. Requesting a measure that is
        not robust to volume conduction raises a
        :class:`~precisionwear.eeg.connectivity.VolumeConductionWarning`.
    per_channel : bool
        Include per-channel features as well as montage averages.
    power_maps : bool
        Also store each band of ``band_table`` as a per-channel log10
        absolute power map (``<band>_log_abs``), the input reliability and
        G-theory need; bad channels are NaN.
    study : Study, optional
        Add to an existing study (e.g. one holding the wristband streams)
        rather than starting a new one. Recordings whose subject, session and
        task are already in its sessions table join those sessions.

    Returns
    -------
    Study
        With a ``sessions`` row per recording (start/end from the recording
        clock when known; ``order`` from ``meta['order']`` or a numeric
        session label), EEG features and maps. A recording that fails (too
        little clean data) is skipped with a :class:`SkippedRecordingWarning`
        rather than costing the rest of the study.
    """
    measures = list(measures)
    _warn_vulnerable(measures)
    study = Study() if study is None else study
    sessions, features = [], []
    maps: dict[tuple[str, str, str], list[SessionMeasure]] = {}
    for rec in recordings:
        if not rec.subject or not rec.session:
            raise ValueError("every recording needs a subject and a session label to enter a Study")
        try:
            pp = _ready(rec, preprocess_kw)
            feats = spectral_features(pp, bands=band_table, **(feature_kw or {}))
            conn = connectivity_set(pp, measures, bands, band_table=band_table, **(connectivity_kw or {})) \
                if measures else {}
        except InsufficientDataError as err:
            warnings.warn(f"skipping {rec.subject} session {rec.session}: {err}", SkippedRecordingWarning,
                          stacklevel=2)
            continue
        features.append(feats.to_long(per_channel=per_channel))
        order = _order(rec)
        timed = rec.start is not None
        sessions.append({"subject": rec.subject, "session": rec.session, "task": rec.task,
                         "start": rec.start if timed else pd.NaT,
                         "end": rec.start + pd.Timedelta(seconds=rec.duration) if timed else pd.NaT,
                         "phase": rec.meta.get("phase", np.nan), "order": order})
        keep = {connectivity_map_name(m, b): c.matrix for (m, b), c in conn.items()}
        if power_maps:
            pw = feats.power.pivot(index="channel", columns="band", values="absolute").reindex(pp.channels)
            with np.errstate(divide="ignore", invalid="ignore"):
                keep.update({power_map_name(b): np.log10(pw[b].to_numpy(float)) for b in pw.columns})
        for name, value in keep.items():
            maps.setdefault(("eeg", rec.task, name), []).append(
                SessionMeasure(rec.subject, rec.session, value, task=rec.task,
                               order=None if np.isnan(order) else order,
                               datetime=np.datetime64(rec.start) if timed else None))
    if not sessions:
        raise ValueError("no recording produced usable EEG estimates; see the warnings above")
    new = pd.DataFrame(sessions)
    if new["order"].isna().all():
        new = new.drop(columns="order")
    if len(study.sessions):
        # a recording made during a session the study already holds (e.g. one built from the fNIRS
        # recordings of the same visit) adds data to that session, not a second copy of it
        key = ["subject", "session", "task"]
        have = pd.MultiIndex.from_frame(study.sessions[key].astype(str))
        new = new[~pd.MultiIndex.from_frame(new[key].astype(str)).isin(have)]
    merged = pd.concat([study.sessions, new], ignore_index=True) if len(study.sessions) else new
    out = Study(participants=study.participants, sessions=merged, streams=study.streams,
                features=study.features, maps=dict(study.maps), meta=dict(study.meta))
    out.add_features(pd.concat(features, ignore_index=True))
    for (mod, task, name), lst in maps.items():
        out.add_maps(mod, task, name, lst)
    return out


def connectivity_maps(recordings: Sequence[EEGRecording], measure: str = "wpli", band: str = "alpha", *,
                      preprocess_kw: Mapping | None = None, **connectivity_kw) -> list[SessionMeasure]:
    """One connectivity matrix per recording as SessionMeasures, ready for :func:`wnirs.analysis.reliability`."""
    _warn_vulnerable([measure])
    out = []
    for rec in recordings:
        try:
            c = connectivity_set(_ready(rec, preprocess_kw), [measure], [band], **connectivity_kw)[(measure, band)]
        except InsufficientDataError as err:
            warnings.warn(f"skipping {rec.subject} session {rec.session}: {err}", SkippedRecordingWarning,
                          stacklevel=2)
            continue
        o = _order(rec)
        out.append(SessionMeasure(rec.subject, rec.session, c.matrix, task=rec.task,
                                  order=None if np.isnan(o) else o))
    return out


def _warn_vulnerable(measures: Sequence[str]) -> None:
    weak = [m for m in measures if m in MEASURES and not MEASURES[m].robust]
    if weak:
        warnings.warn(f"{', '.join(weak)} count(s) zero-lag coupling, so volume conduction is reported as "
                      "connectivity. Head geometry is individual and stable, so these maps will fingerprint "
                      "people by their heads, not their brains. Use wpli, imcoh or pli for anything about "
                      "individuals.", VolumeConductionWarning, stacklevel=3)
