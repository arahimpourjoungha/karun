"""A per-subject daily panel: every modality on one calendar-day time base.

Forecasting in a dense-sampling study is a day-level problem: a person has
tens of days, each with a handful of EMA prompts, a night of sleep, a day of
wrist data and, on some days, a lab session. :func:`daily_panel` puts all of
it on a contiguous grid of calendar days per subject, so that "yesterday"
always means the previous calendar day and a gap is a NaN rather than a
silently skipped row.

Two kinds of columns come out, and the dataset builder treats them
differently:

``daily``
    Observed on most days (EMA item means, nightly sleep and HRV, daily heart
    rate and activity). Used through explicit day lags.
``session``
    Observed only on session days (brain and behaviour features, and minute
    wrist data when it was only recorded around sessions). Used as the last
    value observed before the target day, with its age in days.

The classification is by observed fraction, not by modality name, because the
same wristband measure can be dense in one study and sparse in another.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from ..core import Study
from ..dynamics import daily_table

MINUTE_MEASURES = ("HeartRate", "Steps")
DESIGN = "design"


@dataclass
class Panel:
    """Daily values per subject on a contiguous day grid.

    Attributes
    ----------
    data : DataFrame
        One row per subject x calendar day: ``subject``, ``date``, ``day``
        (days since the subject's first day) and one ``modality:measure``
        column per variable. ``design:*`` columns are fixed by the study
        schedule (treatment phase, weeks since the first session) and are
        therefore known in advance of any day.
    columns : DataFrame
        One row per variable: ``column``, ``modality``, ``measure``,
        ``sampling`` (``daily``, ``session`` or ``known``), ``observed``
        (fraction of days with a value).
    composites : dict
        Composite column -> the component columns it was built from. The
        dataset builder drops components from the predictors of a composite
        target, since their past is already the target's own history.
    """
    data: pd.DataFrame
    columns: pd.DataFrame
    composites: dict[str, list[str]] = field(default_factory=dict)

    @property
    def variables(self) -> list[str]:
        return list(self.columns["column"])

    def composite(self, name: str, weights: Mapping[str, float]) -> "Panel":
        """Add ``name`` as the weighted mean of columns, skipping missing components.

        Use a negative weight for a reverse-keyed item (``{"ema:stressed": 1,
        "ema:relaxed": -1}``). The mean is over the components observed that
        day, so a day with one item skipped still has a value; its scale is
        then that of the observed item, which is acceptable for items on the
        same response scale and is why components should share one.
        """
        missing = [c for c in weights if c not in self.data]
        if missing:
            raise KeyError(f"composite {name!r}: unknown column(s) {missing}; have {self.variables}")
        if ":" not in name:
            raise ValueError(f"composite name must be 'modality:measure', got {name!r}")
        cols = list(weights)
        V = self.data[cols].to_numpy(float) * np.array([weights[c] for c in cols])
        n = np.isfinite(V).sum(1)
        val = np.where(n > 0, np.nansum(V, 1) / np.maximum(n, 1), np.nan)
        data = self.data.assign(**{name: val})
        modality, measure = name.split(":", 1)
        row = pd.DataFrame([{"column": name, "modality": modality, "measure": measure,
                             "sampling": "daily", "observed": float(np.isfinite(val).mean())}])
        columns = pd.concat([self.columns[self.columns.column != name], row], ignore_index=True)
        return replace(self, data=data, columns=columns, composites={**self.composites, name: cols})


def _minute_aggregates(streams: pd.DataFrame, min_wear: float) -> pd.DataFrame:
    """Daily mean heart rate and steps per worn minute, NaN on days worn less than ``min_wear``.

    Steps are recorded as zero while the band is off, so a plain daily sum or
    mean confounds activity with wear time; dividing by the minutes with a
    heart-rate reading (the wear proxy) removes that.
    """
    s = streams[(streams.modality == "wristband") & streams.measure.isin(MINUTE_MEASURES)]
    if s.empty:
        return pd.DataFrame(columns=["subject", "day"])
    g = s.assign(day=s.timestamp.dt.floor("D")).groupby(["subject", "day", "measure"])["value"]
    agg = g.agg(["sum", "mean", "count"]).unstack("measure")
    worn = agg[("count", "HeartRate")] if ("count", "HeartRate") in agg else pd.Series(0, index=agg.index)
    ok = worn >= min_wear * 1440
    out = pd.DataFrame(index=agg.index)
    if ("mean", "HeartRate") in agg:
        out["wristband:HeartRate"] = agg[("mean", "HeartRate")].where(ok)
    if ("sum", "Steps") in agg:
        out["wristband:Steps"] = (agg[("sum", "Steps")] / worn.where(worn > 0)).where(ok)
    return out.reset_index()


def _design_columns(grid: pd.DataFrame, sessions: pd.DataFrame) -> pd.DataFrame:
    """Treatment phase and weeks since the first session, from the schedule alone.

    Treatment counts as on from the day after a subject's last baseline
    session, when the subject has any session not in the baseline phase.
    Subjects without phase information get ``treated = 0`` throughout.
    """
    ses = sessions.dropna(subset=["start"]).assign(day=lambda d: pd.to_datetime(d.start).dt.floor("D"))
    first = ses.groupby("subject")["day"].min()
    phase = ses["phase"].astype(str).str.lower()
    has_phase = ses["phase"].notna() & ~phase.isin(["nan", "none", ""])
    base = ses[has_phase & (phase == "baseline")].groupby("subject")["day"].max()
    treated_subj = set(ses.loc[has_phase & (phase != "baseline"), "subject"])
    last_base = grid["subject"].map(base)
    treated = grid["subject"].isin(treated_subj) & last_base.notna() & (grid["date"] > last_base)
    weeks = (grid["date"] - grid["subject"].map(first)).dt.days / 7.0
    return pd.DataFrame({f"{DESIGN}:treated": treated.astype(float), f"{DESIGN}:weeks": weeks.astype(float)},
                        index=grid.index)


def daily_panel(study: Study, *, min_wear: float = 0.5, session_measures: Sequence[str] | None = None,
                ema_counts: bool = True, dense_threshold: float = 0.5) -> Panel:
    """Aggregate a study to one row per subject x calendar day.

    Parameters
    ----------
    study : Study
    min_wear : float
        Minimum fraction of the day with heart-rate readings for the day's
        minute aggregates to count; below it they are NaN (a short wear
        period over-represents whatever part of the day it covered).
    session_measures : sequence of str, optional
        Session features to include (``measure`` or ``modality:measure``);
        default all. Brain features are numerous and sparse; restricting them
        matters for idiographic models with a few dozen training days.
    ema_counts : bool
        Add ``ema:n_responses``, the number of answered prompts per day.
        Compliance is itself informative when missingness depends on the
        state (people skip prompts when stressed), so it is a legitimate
        predictor, but it also means EMA means are not missing at random.
    dense_threshold : float
        Columns observed on at least this fraction of days are ``daily``,
        the others ``session``.

    Notes
    -----
    Stream values are assigned to the calendar day of their timestamp, so a
    night of sleep (stamped at waking) belongs to the morning it ended. Session
    features are placed on the session's start day (through
    :func:`precisionwear.dynamics.daily_table`). Days are naive local dates.
    """
    other = study.streams[~((study.streams.modality == "wristband")
                            & study.streams.measure.isin(MINUTE_MEASURES))]
    sub = Study(participants=study.participants, sessions=study.sessions, streams=other,
                features=study.features if session_measures is None else study.features[
                    study.features.measure.isin(session_measures)
                    | (study.features.modality + ":" + study.features.measure).isin(session_measures)])
    parts = [daily_table(sub, include_features=len(sub.features) > 0)] if len(other) or len(sub.features) else []
    minute = _minute_aggregates(study.streams, min_wear)
    if len(minute):
        parts.append(minute)
    if ema_counts:
        e = study.streams[study.streams.modality == "ema"]
        if len(e):
            n = (e.assign(day=e.timestamp.dt.floor("D")).groupby(["subject", "day"])["timestamp"].nunique()
                 .rename("ema:n_responses").reset_index())
            parts.append(n)
    if not parts:
        raise ValueError("the study has neither streams nor features to put on a daily panel")
    wide = parts[0]
    for p in parts[1:]:
        wide = wide.merge(p, on=["subject", "day"], how="outer")
    wide = wide.rename(columns={"day": "date"})
    wide["subject"] = wide["subject"].astype(str)

    span = wide.groupby("subject")["date"].agg(["min", "max"])
    grid = pd.concat([pd.DataFrame({"subject": s, "date": pd.date_range(r["min"], r["max"], freq="D")})
                      for s, r in span.iterrows()], ignore_index=True)
    data = grid.merge(wide, on=["subject", "date"], how="left")
    if "ema:n_responses" in data:
        data["ema:n_responses"] = data["ema:n_responses"].fillna(0.0)
    data.insert(2, "day", (data["date"] - data["subject"].map(span["min"])).dt.days)
    if len(study.sessions):
        data = pd.concat([data, _design_columns(data, study.sessions)], axis=1)
    data = data.sort_values(["subject", "day"]).reset_index(drop=True)

    rows = []
    for c in [c for c in data.columns if ":" in c]:
        modality, measure = c.split(":", 1)
        obs = float(data[c].notna().mean())
        sampling = "known" if modality == DESIGN else "daily" if obs >= dense_threshold else "session"
        rows.append({"column": c, "modality": modality, "measure": measure, "sampling": sampling,
                     "observed": obs})
    return Panel(data=data, columns=pd.DataFrame(rows))
