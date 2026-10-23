"""Run the wnirs pipeline over many recordings and collect the results in a Study."""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from wnirs.analysis import connectivity as wnirs_connectivity
from wnirs.analysis import glm as wnirs_glm
from wnirs.io import read_brain_games
from wnirs.preproc import preprocess
from wnirs.qc import channel_qc
from wnirs.types import Hb, Raw

from ..core import Study
from ..errors import PrecisionwearWarning
from .adapter import RecordingResult, add_recordings


class ProcessingWarning(PrecisionwearWarning):
    """A recording could not be processed, or lost a step (no task timing, no usable channels)."""


@dataclass
class Processed:
    """What :func:`process_recordings` produced.

    ``study`` holds the sessions, features and maps; ``results`` the per-recording
    :class:`RecordingResult` objects; ``log`` one row per input file with
    ``status`` (``ok``, ``no_conditions``, ``no_usable_channels``, ``failed``), ``message``,
    ``n_long`` and ``n_usable`` long channels.
    """
    study: Study
    results: list[RecordingResult] = field(default_factory=list)
    log: pd.DataFrame = field(default_factory=pd.DataFrame)


def apply_qc(hb: Hb, qc: pd.DataFrame) -> np.ndarray:
    """Blank the channels that failed QC (in place); return the usable mask.

    Failed channels become NaN in the analysis copies, which is how wnirs's
    GLM and connectivity skip a channel, and their status records the failed
    gates. A channel preprocessing already blanked stays unusable.
    """
    passed = qc["Pass"].to_numpy(bool)
    if passed.size != hb.hbo.shape[1]:
        raise ValueError(f"QC table has {passed.size} channels, the recording {hb.hbo.shape[1]}")
    status = hb.channel_status.astype(object)
    failed = ~passed & (status == "ok")
    status[failed] = qc["Reason"].astype(str).to_numpy()[failed]
    hb.channel_status = status
    hb.hbo[:, ~passed] = np.nan
    hb.hbr[:, ~passed] = np.nan
    return passed & hb.usable & np.isfinite(hb.hbo).any(axis=0)


def process_recordings(files: Iterable[str | Path], *, study: Study | None = None,
                       reader: Callable[..., Raw] = read_brain_games, reader_options: Mapping | None = None,
                       preprocess_options: Mapping | None = None, qc: bool = True,
                       qc_thresholds: Mapping[str, float | None] | None = None, glm_options: Mapping | None = None,
                       contrasts: Sequence[str] | None = None, connectivity: Sequence[str] = ("HbO",),
                       connectivity_options: Mapping | None = None, **feature_options) -> Processed:
    """Read, preprocess, quality-check and analyse each recording, then fill a Study.

    Per file: ``reader`` (default :func:`wnirs.io.read_brain_games`) ->
    :func:`wnirs.preproc.preprocess` -> :func:`wnirs.qc.channel_qc` (failing
    channels blanked, see :func:`apply_qc`) -> :func:`wnirs.analysis.glm` and
    the ``contrasts`` (default: the task's usual contrasts; ``"task"``, every
    condition against baseline, is the one specification valid for every
    paradigm) when the recording has task conditions ->:func:`wnirs.analysis.connectivity` for each
    chromophore in ``connectivity``. Results are added with
    :func:`~precisionwear.fnirs.add_recordings`; ``feature_options``
    (``min_channels``, ``chromophores``, ``stats``...) are passed on to it.

    A file that fails is logged and warned about, not raised: in a study of
    hundreds of recordings one corrupt file must not cost the rest. A
    recording without task timing (no behavioural companion) still gives
    connectivity, and is logged as ``no_conditions``.

    Session start is the recording time the reader reports
    (``raw.meta["recorded_at"]``) and its end that plus the recording length,
    on the local clock of the device.
    """
    study = Study() if study is None else study
    results, log = [], []
    for f in map(Path, files):
        entry = {"file": str(f), "subject": None, "session": None, "task": None, "status": "failed",
                 "message": "", "n_long": 0, "n_usable": 0}
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                rec, status, message = _process_one(f, reader, reader_options, preprocess_options, qc,
                                                    qc_thresholds, glm_options, contrasts, connectivity,
                                                    connectivity_options)
        except Exception as e:      # noqa: BLE001 -- one bad file is logged, never fatal for the batch
            entry["message"] = f"{type(e).__name__}: {e}"
            warnings.warn(f"{f.name} could not be processed: {entry['message']}", ProcessingWarning, stacklevel=2)
            log.append(entry)
            continue
        results.append(rec)
        entry.update(subject=rec.subject, session=rec.session, task=rec.task, status=status, message=message,
                     n_long=int(rec.is_long.sum()), n_usable=int((rec.usable & rec.is_long).sum()))
        if message:
            warnings.warn(f"{f.name}: {message}", ProcessingWarning, stacklevel=2)
        log.append(entry)
    add_recordings(study, results, **feature_options)
    return Processed(study=study, results=results, log=pd.DataFrame(log))


def _process_one(f: Path, reader, reader_options, preprocess_options, qc: bool, qc_thresholds, glm_options,
                 contrasts, conn_chromophores, connectivity_options) -> tuple[RecordingResult, str, str]:
    raw = reader(f, **(reader_options or {}))
    hb = preprocess(raw, **(preprocess_options or {}))
    usable = hb.usable.copy()
    if qc:
        usable = apply_qc(hb, channel_qc(raw, hb, thresholds=qc_thresholds))
    start = pd.Timestamp(raw.meta["recorded_at"]) if raw.meta.get("recorded_at") is not None else None
    end = start + pd.Timedelta(seconds=float(raw.time[-1] - raw.time[0])) if start is not None else None
    rec = RecordingResult(subject=str(raw.subject), session=str(raw.session), task=str(raw.task),
                          layout=hb.layout, usable=usable, start=start, end=end, file=f)
    status, message = "ok", ""
    is_long = rec.is_long
    if not (usable & is_long).any():
        return rec, "no_usable_channels", "no usable long channels after quality control"
    if len(hb.conditions):
        fit = wnirs_glm(hb, **(glm_options or {}))
        rec.contrasts = RecordingResult.from_glm(fit, rec.session, contrasts=contrasts).contrasts
    else:
        status, message = "no_conditions", "no task conditions (no behavioural timing); connectivity only"
    for chromo in conn_chromophores:
        rec.connectivity[chromo] = wnirs_connectivity(hb, chromophore=chromo.lower(), **(connectivity_options or {}))
    return rec, status, message
