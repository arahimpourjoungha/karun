"""Getting session-level data out of a Study, whichever modality produced it.

Every longitudinal and coupling analysis takes a ``source``:

* a maps key ``(modality, task, measure)``, e.g. ``("fnirs", "NBack", "hbo_beta/task")``:
  one multivariate pattern per session, whose *elements* are channels or
  connectivity edges;
* one or more feature names (``"measure"`` or ``"modality:measure"``): one
  number per session each, and together they form a per-session profile
  whose elements are the features (EMA items, wristband summaries).

Both are reduced to the same two views: a long table of finite values
(subject, session, element, value, order, phase, start, arm), and a list of
:class:`wnirs.analysis.SessionMeasure` for the wnirs machinery, with the
study's session order attached so time-ordered analyses use it.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Sequence

import numpy as np
import pandas as pd
from wnirs.analysis import SessionMeasure
from wnirs.analysis.sessions import stack

from ..conventions import TimeAxis, check_time_axis, resolve_feature
from ..core import Study
from ..design.shape import session_table

Source = tuple[str, str, str] | str | Sequence[str]
LONG_COLUMNS = ["subject", "session", "element", "value", "order", "phase", "start", "arm"]


def is_map_key(study: Study, source) -> bool:
    return isinstance(source, tuple) and len(source) == 3 and tuple(source) in study.maps


def resolve_features(study: Study, names: str | Sequence[str]) -> list[str]:
    """Feature names as unambiguous ``modality:measure`` labels.

    A bare measure name is accepted when exactly one modality has it; when two
    do (``ema:stress`` and ``wristband:stress``) the caller must say which.
    """
    names = [names] if isinstance(names, str) else list(names)
    if not names:
        raise ValueError("No features named.")
    f = study.features
    labels = (f["modality"] + ":" + f["measure"]).unique() if len(f) else np.array([], str)
    return list(dict.fromkeys(resolve_feature(labels, n) for n in map(str, names)))


def feature_wide(study: Study, names: str | Sequence[str], *, task: str | None = None) -> pd.DataFrame:
    """One row per subject x session with one column per named feature, plus session columns.

    Features recorded under several tasks are averaged over tasks unless
    ``task`` selects one (task-free features, task ``'all'``, are always kept).
    Sessions with none of the features are dropped; partly missing rows stay
    with NaN.
    """
    labels = resolve_features(study, names)
    f = study.features.assign(label=study.features["modality"] + ":" + study.features["measure"])
    f = f[f["label"].isin(labels) & np.isfinite(f["value"])]
    if task is not None:
        f = f[(f["task"] == task) | (f["task"] == "all")]
    W = f.pivot_table(index=["subject", "session"], columns="label", values="value", aggfunc="mean")
    W = W.reindex(columns=labels).reset_index()
    W.columns.name = None
    W = W.merge(session_table(study), on=["subject", "session"], how="left")
    return W.sort_values(["subject", "order", "session"], kind="stable", ignore_index=True)


def long_table(study: Study, source: Source, *, task: str | None = None) -> pd.DataFrame:
    """Finite session values of ``source`` in long form (see module docstring)."""
    if is_map_key(study, source):
        maps = session_measures(study, source)[0]
        st = stack(maps)
        n_el = st.V.shape[0]
        T = pd.DataFrame({"subject": np.repeat(st.subject, n_el), "session": np.repeat(st.session, n_el),
                          "element": np.tile([f"e{i + 1}" for i in range(n_el)], len(maps)),
                          "value": st.V.T.ravel()})
        T = T.merge(session_table(study), on=["subject", "session"], how="left")
    else:
        W = feature_wide(study, source, task=task)
        labels = resolve_features(study, source)
        T = W.melt(id_vars=[c for c in W.columns if c not in labels], value_vars=labels,
                   var_name="element", value_name="value")
    T = T[np.isfinite(T["value"].to_numpy(float))]
    return T[LONG_COLUMNS].sort_values(["element", "subject", "order", "session"], kind="stable",
                                       ignore_index=True)


def session_measures(study: Study, source: Source, *,
                     task: str | None = None) -> tuple[list[SessionMeasure], list[str]]:
    """``source`` as SessionMeasure objects (with the study's order) and the element labels.

    Map sessions keep their own ``order`` when set; otherwise the study's
    resolved session order is attached. For features each session's measure
    is the vector of the named features, NaN where one is missing.
    """
    sess = session_table(study).set_index(["subject", "session"])["order"]
    if is_map_key(study, source):
        maps = study.session_measures(*source)
        out = []
        for m in maps:
            o = m.order if m.order is not None else sess.get((str(m.subject), str(m.session)), np.nan)
            out.append(replace(m, subject=str(m.subject), session=str(m.session),
                               order=None if not np.isfinite(o) else float(o)))
        if not out:
            raise ValueError(f"The maps for {source} are empty.")
        n_el = stack(out).V.shape[0]
        return out, [f"e{i + 1}" for i in range(n_el)]
    labels = resolve_features(study, source)
    W = feature_wide(study, labels, task=task)
    V = W[labels].to_numpy(float)
    out = [SessionMeasure(subject=str(s), session=str(ss), measure=V[i], task=task or "all",
                          order=float(o) if np.isfinite(o) else None)
           for i, (s, ss, o) in enumerate(zip(W["subject"], W["session"], W["order"].to_numpy(float)))]
    return out, labels


def sessions_frame(maps: Sequence[SessionMeasure], study: Study) -> pd.DataFrame:
    """subject, session, order, phase, arm of a list of maps (for the design gate's shape)."""
    T = pd.DataFrame({"subject": [m.subject for m in maps], "session": [m.session for m in maps],
                      "order": [np.nan if m.order is None else m.order for m in maps]})
    extra = session_table(study)[["subject", "session", "phase", "arm"]]
    return T.merge(extra, on=["subject", "session"], how="left")


def time_axis(table: pd.DataFrame, time: TimeAxis = "order") -> pd.Series:
    """Time since each subject's first session: in sessions (``order``) or days (``start``)."""
    check_time_axis(time)
    if time == "order":
        t = pd.to_numeric(table["order"], errors="coerce")
        return t - t.groupby(table["subject"]).transform("min")
    s = pd.to_datetime(table["start"])
    if s.isna().any():
        raise ValueError("time='start' needs a start time on every session.")
    return (s - s.groupby(table["subject"]).transform("min")).dt.total_seconds() / 86400.0
