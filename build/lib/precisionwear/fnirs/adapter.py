"""From wnirs per-recording results to Study features and maps.

One recording (subject x session x task) yields:

maps (for reliability, fingerprinting, G-theory)
    ``("fnirs", task, "<chromophore>_<stat>/<contrast>")``: the per-channel
    contrast statistic over the long channels, as a
    :class:`wnirs.analysis.SessionMeasure`; channels excluded by quality
    control stay NaN rather than being dropped, so every session's map has the
    same channels in the same order.
    ``("fnirs", task, "<chromophore>_z/connectivity")``: the Fisher-z
    connectivity matrix.
features (one number per session)
    ``<chromophore>_<stat>/<contrast>/<region>`` for every prefrontal region,
    lateral (``L_dlPFC``) and bilateral (``dlPFC``), NaN-free: a region with
    fewer usable channels than ``min_channels`` gets no feature;
    ``<chromophore>_mean_z/connectivity``, the mean off-diagonal Fisher z;
    ``usable_fraction``, the share of long channels that were usable.

Names are built by :func:`feature_name`, so other modules can construct them
rather than parse them. ``<contrast>`` is the contrast formula with its spaces
removed (``2-Back-0-Back``), or :data:`TASK_CONTRAST` (``task``): every
condition averaged against the implicit baseline, which is what a single
"activation" map of a session means and what
:func:`precisionwear.simulate.simulate_study` plants. The simulator names its
maps and features by this same convention, so a study simulated directly and
one rebuilt from its raw files have the same keys.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from wnirs.analysis import Connectivity, GLMResult, SessionMeasure, contrast, default_contrasts

from ..core import Study, normalise_sessions
from .regions import assign_regions, region_summary

MODALITY = "fnirs"
TASK_CONTRAST = "task"


def task_contrast(glm: GLMResult) -> np.ndarray:
    """Weights averaging every condition regressor: task against the implicit baseline.

    This is the contrast that does not depend on the paradigm's condition
    names, so one specification serves every task of a study. It leans on
    whatever unmodelled rest the recording has (see
    :func:`wnirs.analysis.default_contrasts` for why a differential contrast is
    usually the one to report); its use here is a session-level activation
    map, which is what tracking a person's overall task response needs.
    """
    w = np.array([float(n in glm.conditions) for n in glm.names])
    if not w.any():
        raise ValueError(f"no condition regressors among {list(glm.names)}")
    return w / w.sum()


def feature_name(chromophore: str, stat: str, source: str, region: str | None = None) -> str:
    """``feature_name("HbO", "Beta", "2-Back - 0-Back", "L_dlPFC")`` -> ``"hbo_beta/2-Back-0-Back/L_dlPFC"``."""
    parts = [f"{chromophore.lower()}_{stat.lower()}", re.sub(r"\s+", "", source)]
    return "/".join(parts + ([region] if region else []))


@dataclass
class RecordingResult:
    """Everything kept from one fNIRS recording.

    ``contrasts`` maps a contrast name to the table :func:`wnirs.analysis.contrast`
    returns (one row per channel x chromophore). ``connectivity`` maps a
    chromophore (``"HbO"``/``"HbR"``) to a :class:`wnirs.analysis.Connectivity`.
    ``usable`` marks the layout channels that survived quality control.
    """
    subject: str
    session: str
    task: str
    layout: pd.DataFrame
    contrasts: dict[str, pd.DataFrame] = field(default_factory=dict)
    connectivity: dict[str, Connectivity] = field(default_factory=dict)
    usable: np.ndarray | None = None
    start: pd.Timestamp | None = None
    end: pd.Timestamp | None = None
    file: Path | None = None

    @classmethod
    def from_glm(cls, glm: GLMResult, session: str, *, contrasts: Sequence[str] | None = None,
                 **kwargs) -> "RecordingResult":
        """Build from a GLM fit, testing ``contrasts`` (default: the task's usual ones).

        A contrast is a formula over the GLM's regressor names or
        :data:`TASK_CONTRAST` (see :func:`task_contrast`).
        """
        specs = list(contrasts) if contrasts is not None else default_contrasts(glm.conditions)
        tables = {s: contrast(glm, task_contrast(glm), name=s) if s == TASK_CONTRAST else contrast(glm, s)
                  for s in specs}
        return cls(subject=str(glm.subject), session=str(session), task=str(glm.task), layout=glm.layout,
                   contrasts=tables, **kwargs)

    @property
    def is_long(self) -> np.ndarray:
        return (self.layout["Type"].to_numpy() == 1) if "Type" in self.layout else np.ones(len(self.layout), bool)


def contrast_vector(table: pd.DataFrame, chromophore: str = "HbO", stat: str = "Beta",
                    n_channels: int | None = None) -> np.ndarray:
    """One contrast statistic per layout channel (NaN where the channel was not tested)."""
    t = table[table["Chromophore"].str.lower() == chromophore.lower()]
    if stat not in t:
        raise KeyError(f"contrast table has no column {stat!r}; have {list(t.columns)}")
    n = int(t["Channel"].max()) if n_channels is None else n_channels
    out = np.full(n, np.nan)
    out[t["Channel"].to_numpy(int) - 1] = t[stat].to_numpy(float)
    return out


def recording_features(rec: RecordingResult, *, regions: pd.DataFrame | None = None, min_channels: int = 2,
                       chromophores: Sequence[str] = ("HbO", "HbR"), stats: Sequence[str] = ("Beta",),
                       lateral: bool = True, bilateral: bool = True) -> pd.DataFrame:
    """Region, connectivity and quality features of one recording (long ``FEATURE_COLUMNS``)."""
    reg = assign_regions(rec.layout) if regions is None else regions
    usable = np.ones(len(rec.layout), bool) if rec.usable is None else np.asarray(rec.usable, bool)
    rows: list[tuple[str, float]] = []
    for name, table in rec.contrasts.items():
        for chromo in chromophores:
            for stat in stats:
                v = contrast_vector(table, chromo, stat, len(rec.layout))
                s = region_summary(v, reg, usable=usable, min_channels=min_channels, lateral=lateral,
                                   bilateral=bilateral).dropna(subset=["value"])
                rows += [(feature_name(chromo, stat, name, k), x) for k, x in zip(s.key, s.value)]
    for chromo, conn in rec.connectivity.items():
        z = _upper(conn.Z if conn.Z is not None else np.arctanh(conn.R))
        if np.isfinite(z).any():
            rows.append((f"{chromo.lower()}_mean_z/connectivity", float(np.nanmean(z))))
    rows.append(("usable_fraction", float(usable[rec.is_long].mean()) if rec.is_long.any() else np.nan))
    return pd.DataFrame({"subject": rec.subject, "session": rec.session, "task": rec.task, "modality": MODALITY,
                         "measure": [r[0] for r in rows], "value": [r[1] for r in rows]})


def recording_maps(rec: RecordingResult, *, chromophores: Sequence[str] = ("HbO", "HbR"),
                   stats: Sequence[str] = ("Beta",)) -> dict[tuple[str, str, str], SessionMeasure]:
    """Per-channel contrast maps (long channels only) and connectivity matrices of one recording."""
    when = np.datetime64(pd.Timestamp(rec.start), "ns") if rec.start is not None and pd.notna(rec.start) else None
    usable = None if rec.usable is None else np.asarray(rec.usable, bool)
    out = {}
    for name, table in rec.contrasts.items():
        for chromo in chromophores:
            for stat in stats:
                v = contrast_vector(table, chromo, stat, len(rec.layout))
                if usable is not None:
                    v = np.where(usable, v, np.nan)
                out[(MODALITY, rec.task, feature_name(chromo, stat, name))] = SessionMeasure(
                    rec.subject, rec.session, v[rec.is_long], task=rec.task, datetime=when)
    for chromo, conn in rec.connectivity.items():
        Z = conn.Z if conn.Z is not None else np.arctanh(conn.R)
        out[(MODALITY, rec.task, f"{chromo.lower()}_z/connectivity")] = SessionMeasure(
            rec.subject, rec.session, Z, task=rec.task, datetime=when)
    return out


def add_recordings(study: Study, results: Iterable[RecordingResult], **options) -> Study:
    """Add recordings' sessions, features and maps to ``study`` (in place, returned for chaining).

    ``options`` go to :func:`recording_features` (``min_channels``,
    ``chromophores``, ``stats``, ``lateral``, ``bilateral``, ``regions``);
    ``chromophores`` and ``stats`` also choose the maps. A session row is
    added for each recording not already in ``study.sessions``; sessions
    whose ``order`` is unknown are numbered by the earliest start of the
    session within the subject, so the tasks of one visit share one position.
    """
    results = list(results)
    map_opts = {k: options[k] for k in ("chromophores", "stats") if k in options}
    feats = [recording_features(r, **options) for r in results]
    if feats:
        study.add_features(pd.concat(feats, ignore_index=True))
    for r in results:
        for (mod, task, measure), sm in recording_maps(r, **map_opts).items():
            study.add_maps(mod, task, measure, [sm])
    new = pd.DataFrame([{"subject": r.subject, "session": r.session, "task": r.task, "start": r.start,
                         "end": r.end} for r in results])
    if len(new):
        study.sessions = _merge_sessions(study.sessions, new)
    return study


def _merge_sessions(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    key = ["subject", "session", "task"]
    new = new.assign(subject=new.subject.astype(str), session=new.session.astype(str), order=np.nan, _new=True)
    if len(old):
        have = set(old[key].astype(str).apply(tuple, axis=1))
        new = new[~new[key].apply(tuple, axis=1).isin(have)]
    both = normalise_sessions(pd.concat([old.assign(_new=False), new], ignore_index=True) if len(old) else new)
    first = both.groupby(["subject", "session"])["start"].transform("min").fillna(pd.Timestamp.max)
    rank = first.groupby(both["subject"]).rank(method="dense")
    fresh = both.pop("_new").astype(bool)
    both.loc[fresh, "order"] = rank[fresh]
    return both


def _upper(M: np.ndarray) -> np.ndarray:
    i, j = np.triu_indices(M.shape[0], 1)
    return M[i, j]
