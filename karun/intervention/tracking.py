"""Responsive features: choose them without circularity, follow them, time them.

Picking the features whose treatment - baseline difference is largest and
then showing that they step at the switch proves nothing: they step because
that is how they were picked. :func:`responsive_features` therefore chooses
on one half of each person's sessions and tests on the other half (and then
swaps the halves). :func:`track_features` follows a chosen set over all
sessions, and :func:`response_lags` fits change points to that set and to
behaviour or EMA series, to ask whether behaviour changes after the brain.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from wnirs.analysis.change_point import fit_series

from ..core import Study
from ._common import FEATURE, Labels, TimeAxis, feature_table
from .effects import _g_rows


@dataclass
class ResponsiveSelection:
    """Cross-validated responsive-feature selection.

    Attributes
    ----------
    cv : DataFrame
        One row per subject x fold: n_features, n_selected, d_select (mean
        selection-half difference of the chosen features), d_heldout (held-out
        treatment - baseline difference of the set mean), t and p_heldout
        (Welch, one-sided in the chosen direction), n_treatment and
        n_baseline (held-out sessions), sign_agreement (fraction of chosen
        features whose held-out difference has the chosen sign).
    selected : DataFrame
        The features chosen on *all* sessions (subject, modality, task,
        measure, statistic), for following over time. Their own step at the
        switch is circular; ``cv`` is the evidence that the choice
        generalises.
    """
    cv: pd.DataFrame
    selected: pd.DataFrame


def _halves(treated: np.ndarray) -> np.ndarray:
    """Alternate sessions between halves 0 and 1 within each arm, in time order."""
    half = np.empty(treated.size, int)
    for arm in (False, True):
        k = np.flatnonzero(treated == arm)
        half[k] = np.arange(k.size) % 2
    return half


def _statistic(V: np.ndarray, treated: np.ndarray, on: str) -> np.ndarray:
    """Per-feature treatment - baseline difference (rows of V are features)."""
    if on == "g":
        M = np.broadcast_to(treated, V.shape)
        X = np.where(np.isfinite(V), V, 0.0)
        return np.where(np.isfinite(V).all(axis=1), _g_rows(X, M), np.nan)
    with np.errstate(invalid="ignore"):
        nt, nb = np.isfinite(V[:, treated]).sum(1), np.isfinite(V[:, ~treated]).sum(1)
        mt = np.nansum(V[:, treated], axis=1) / np.where(nt > 0, nt, np.nan)
        mb = np.nansum(V[:, ~treated], axis=1) / np.where(nb > 0, nb, np.nan)
    return mt - mb


def _set_mean(V: np.ndarray, rows: np.ndarray, min_present: int) -> np.ndarray:
    S = V[rows]
    n = np.isfinite(S).sum(axis=0)
    return np.where(n >= min(min_present, rows.size), np.nansum(S, axis=0) / np.maximum(n, 1), np.nan)


def responsive_features(study: Study, *, threshold: float, on: Literal["difference", "g"] = "difference",
                        baseline: Labels = "baseline", treatment: Labels = "treatment",
                        modalities: Sequence[str] | None = None, measures: Sequence[str] | None = None,
                        tasks: Sequence[str] | None = None, min_present: int = 2,
                        time: TimeAxis = "order") -> ResponsiveSelection:
    """Select features whose treatment - baseline difference passes ``threshold``, cross-validated.

    Within each person, sessions are split into two halves by alternating
    within each arm in time order, so both halves span the study and contain
    both arms. On the selection half every feature's treatment - baseline
    difference (``on="difference"``, in feature units, or ``on="g"``) is
    computed and features beyond ``threshold`` are chosen (``>= threshold``
    when it is positive, ``<= threshold`` when negative). On the held-out half
    the chosen set's per-session mean is compared between arms. The halves
    then swap.

    What it can conclude: whether a set chosen for responding to treatment
    keeps responding in sessions that played no part in choosing it; under no
    true effect the held-out test is a valid one-sided test (the halves share
    no sessions). What it cannot: the held-out sessions interleave in time
    with the selection sessions, so the comparison still contains drift
    between phases exactly as the naive one does, and the two folds swap
    roles and are not independent replications.

    Parameters
    ----------
    threshold : float
        Non-zero; its sign sets the direction.
    min_present : int
        Sessions where fewer chosen features have a value get no set mean.
    """
    if threshold == 0 or not np.isfinite(threshold):
        raise ValueError("threshold must be finite and non-zero; its sign sets the direction of response.")
    if on not in ("difference", "g"):
        raise ValueError(f"on must be 'difference' or 'g', not {on!r}.")
    sign = np.sign(threshold)
    F = feature_table(study, baseline, treatment, modalities=modalities, measures=measures, tasks=tasks,
                      time=time)
    cv, chosen = [], []
    for sb, q in F.groupby("subject", sort=True):
        X = q.pivot_table(index=FEATURE, columns="time", values="value", aggfunc="mean")
        trt = q.drop_duplicates("time").set_index("time")["treated"].reindex(X.columns).to_numpy(bool)
        if min(trt.sum(), (~trt).sum()) < 4:
            continue
        V, half = X.to_numpy(float), _halves(trt)
        for fold in (0, 1):
            sel, test = half == fold, half != fold
            stat = _statistic(V[:, sel], trt[sel], on)
            rows = np.flatnonzero(sign * stat >= abs(threshold))
            row = dict(subject=sb, fold=fold + 1, n_features=len(X), n_selected=rows.size)
            if rows.size:
                y = _set_mean(V[:, test], rows, min_present)
                a, b = y[trt[test]], y[~trt[test]]
                a, b = a[np.isfinite(a)], b[np.isfinite(b)]
                d_feat = _statistic(V[np.ix_(rows, np.flatnonzero(test))], trt[test], "difference")
                if a.size >= 2 and b.size >= 2:
                    r = stats.ttest_ind(a, b, equal_var=False, alternative="greater" if sign > 0 else "less")
                    t, p = float(r.statistic), float(r.pvalue)
                else:
                    t = p = np.nan
                row |= dict(d_select=float(np.mean(stat[rows])), d_heldout=a.mean() - b.mean(), t=t,
                            p_heldout=p, n_treatment=a.size, n_baseline=b.size,
                            sign_agreement=float(np.mean(sign * d_feat[np.isfinite(d_feat)] > 0)))
            cv.append(row)
        stat = _statistic(V, trt, on)
        keep = sign * stat >= abs(threshold)
        chosen.append(X.index[keep].to_frame(index=False).assign(subject=sb, statistic=stat[keep]))
    if not cv:
        raise ValueError("No subject has 4+ sessions in each arm; two halves need 2+ per arm each.")
    cols = ["subject", "fold", "n_features", "n_selected", "d_select", "d_heldout", "t", "p_heldout",
            "n_treatment", "n_baseline", "sign_agreement"]
    selected = pd.concat(chosen, ignore_index=True)[["subject", *FEATURE, "statistic"]]
    return ResponsiveSelection(pd.DataFrame(cv).reindex(columns=cols), selected)


def track_features(study: Study, selected: pd.DataFrame, *, baseline: Labels = "baseline",
                   treatment: Labels = "treatment", min_present: int = 2, time: TimeAxis = "order") -> pd.DataFrame:
    """Per-session mean of each subject's chosen feature set.

    Parameters
    ----------
    selected : DataFrame
        subject, modality, task, measure; e.g. ``responsive_features(...).selected``.
        A set chosen on one person can be followed in another (pass rows with
        the other subject's id), which is an independent test of whether the
        same features respond at that person's switch.

    Returns
    -------
    DataFrame
        subject, session, time, phase, treated, value (mean over the set),
        n_present.
    """
    F = feature_table(study, baseline, treatment, time=time)
    F = F.merge(selected[["subject", *FEATURE]].drop_duplicates(), on=["subject", *FEATURE], how="inner")
    if not len(F):
        raise ValueError("None of the selected features is present in the study.")
    out = (F.groupby(["subject", "session", "time", "phase", "treated"], as_index=False)
           .agg(value=("value", "mean"), n_present=("value", "size")))
    n_set = selected.groupby("subject").size()
    need = np.minimum(min_present, out["subject"].map(n_set))
    out.loc[out["n_present"] < need, "value"] = np.nan
    return out.sort_values(["subject", "time"], ignore_index=True)


def response_lags(study: Study, reference: pd.DataFrame, *, measures: Sequence[str],
                  baseline: Labels = "baseline", treatment: Labels = "treatment", n_perm: int = 1000,
                  min_shift: int = 3, time: TimeAxis = "order",
                  rng: np.random.Generator | int | None = None) -> pd.DataFrame:
    """Change points of a reference series and of behaviour/EMA measures, and their lags.

    Each series (per subject: the ``reference`` set mean, typically from
    :func:`track_features`, and every measure in ``measures``, matched like
    :meth:`Study.wide` columns, e.g. ``"behaviour:accuracy"``) is fitted with
    constant, trend and step models by :func:`wnirs.analysis.change_point.fit_series`
    (BIC choice, permutation p for the step). The step time is the time of the
    first session after the best split. ``lag`` is a series' step time minus
    the reference's (positive: the measure changes after the brain set);
    ``lag_to_switch`` is the step time minus the treatment start.

    What it can conclude: the ordering of step locations, descriptively. What
    it cannot: a step location in a short noisy series is uncertain by
    several sessions, so a lag of one or two sessions is not distinguishable
    from zero; a reference set chosen for its treatment - baseline difference
    steps at the switch partly by construction; and with blocked phases a
    step at the switch is confounded with anything else that happened then.
    Read ``p_step`` and ``model`` before reading a lag: a lag between series
    that are best described as constant means nothing.

    Returns
    -------
    DataFrame
        subject, series, n, model, step_time, step_size, p_step, p_trend,
        switch_time, lag, lag_to_switch.
    """
    rng = np.random.default_rng(rng)
    F = feature_table(study, baseline, treatment, measures=measures, time=time)
    F["series"] = F["modality"] + ":" + F["measure"]
    long = pd.concat([reference.assign(series="reference")[["subject", "time", "treated", "series", "value"]],
                      F.groupby(["subject", "time", "treated", "series"], as_index=False)["value"].mean()],
                     ignore_index=True)
    rows = []
    for (sb, name), q in long.dropna(subset=["value"]).groupby(["subject", "series"], sort=False):
        q = q.sort_values("time")
        y, t = q["value"].to_numpy(float), q["time"].to_numpy(float)
        switch = t[q["treated"].to_numpy(bool)].min() if q["treated"].any() else np.nan
        row = dict(subject=sb, series=name, n=y.size, switch_time=switch)
        if y.size >= 2 * min_shift + 2:
            model, _, at, size, p_trend, p_step = fit_series(y, t, n_perm=n_perm, min_shift=min_shift, rng=rng)
            row |= dict(model=model, step_time=t[int(at)] if np.isfinite(at) else np.nan, step_size=size,
                        p_step=p_step, p_trend=p_trend)
        rows.append(row)
    out = pd.DataFrame(rows).reindex(columns=["subject", "series", "n", "model", "step_time", "step_size",
                                              "p_step", "p_trend", "switch_time"])
    ref = out[out["series"] == "reference"].set_index("subject")["step_time"]
    out["lag"] = out["step_time"] - out["subject"].map(ref)
    out["lag_to_switch"] = out["step_time"] - out["switch_time"]
    out["_later"] = out["series"] != "reference"
    return out.sort_values(["subject", "_later", "series"], ignore_index=True).drop(columns="_later")
