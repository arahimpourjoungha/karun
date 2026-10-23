"""Time-respecting evaluation against the baselines that are easy to forget.

Three protocols, all scored on exactly the same rows (each subject's rows
after its first ``min_train``), so their numbers are directly comparable:

``within``  (idiographic, rolling origin)
    For each subject, origins every ``step`` rows after the first
    ``min_train``; the model is fitted on that subject's rows before the
    origin (minus a ``gap``-day embargo) and predicts the next ``step`` rows.
``loso``    (nomothetic, leave one subject out)
    Fitted on every other subject, all their rows; predicts the held-out
    subject. Tests whether what was learned transfers to a new person.
``hybrid``  (pooled + personalised)
    The leave-one-subject-out fit, then personalised at each rolling origin
    on the held-out subject's own past (``model.personalize``) and
    predicting the next block.

Skill is ``1 - MSE_model / MSE_baseline`` per subject, against
``persistence`` (yesterday's value), ``person_mean`` (the subject's running
mean) and ``ar1`` (the subject's running AR(1)). Each is a forecast from
the subject's past only, recomputed at every row, so the baselines use at
least as much information as any model. The summary reports the mean
across subjects with a t interval and a paired test on the per-subject
MSEs: subjects, not rows, are the independent units.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from .dataset import BASELINES, Dataset, check_lags

PROTOCOLS = ("within", "loso", "hybrid")


@dataclass
class Fold:
    """One fitted model and the rows it predicted."""
    subject: str
    fold: int
    model: object
    features: list[str]
    test: np.ndarray


@dataclass
class Evaluation:
    """Out-of-sample predictions of one model under one protocol.

    ``predictions`` has subject, date, day, fold, y, pred and one column per
    baseline. ``folds`` keeps every fitted model (for permutation importance).
    """
    name: str
    protocol: str
    predictions: pd.DataFrame
    folds: list[Fold] = field(repr=False, default_factory=list)

    def scores(self, against: Sequence[str] = BASELINES) -> pd.DataFrame:
        """Per subject: rows scored, MSE of the model and of each baseline, and skill against each."""
        return subject_scores(self.predictions, "pred", against)

    def summary(self, against: Sequence[str] = BASELINES) -> pd.DataFrame:
        """Per baseline: mean skill across subjects, its SE and 95 % t interval, median, pooled skill and p."""
        out = summarise_skill(self.predictions, "pred", against)
        out.insert(0, "protocol", self.protocol)
        out.insert(0, "model", self.name)
        return out


def subject_scores(pred: pd.DataFrame, column: str, against: Sequence[str]) -> pd.DataFrame:
    ok = pred[[column, "y", *against]].notna().all(axis=1)
    p = pred[ok]
    rows = []
    for s, g in p.groupby("subject", sort=True):
        row = {"subject": s, "n": len(g), "mse": float(np.mean((g[column] - g.y) ** 2))}
        for b in against:
            mb = float(np.mean((g[b] - g.y) ** 2))
            row[f"mse_{b}"] = mb
            row[f"skill_{b}"] = 1.0 - row["mse"] / mb if mb > 0 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def _mean_ci(x: np.ndarray) -> tuple[float, float, float, float]:
    x = x[np.isfinite(x)]
    if x.size < 2:
        return (float(x.mean()) if x.size else np.nan, np.nan, np.nan, np.nan)
    m, se = float(x.mean()), float(x.std(ddof=1) / np.sqrt(x.size))
    h = float(stats.t.ppf(0.975, x.size - 1)) * se
    return m, se, m - h, m + h


def summarise_skill(pred: pd.DataFrame, column: str, against: Sequence[str]) -> pd.DataFrame:
    """Skill of ``column`` against each reference column, summarised over subjects.

    ``p_t`` is a paired t test and ``p_wilcoxon`` a signed-rank test of the
    per-subject MSE differences (two-sided); ``pooled_skill`` uses all rows
    together and so weights subjects by their number of rows.
    """
    sc = subject_scores(pred, column, against)
    ok = pred[[column, "y", *against]].notna().all(axis=1)
    rows = []
    for b in against:
        m, se, lo, hi = _mean_ci(sc[f"skill_{b}"].to_numpy(float))
        d = (sc["mse"] - sc[f"mse_{b}"]).to_numpy(float)
        p_t = float(stats.ttest_1samp(d, 0.0).pvalue) if d.size > 1 and d.std() > 0 else np.nan
        p_w = float(stats.wilcoxon(d).pvalue) if d.size > 1 and np.any(d != 0) else np.nan
        mse = np.mean((pred.loc[ok, column] - pred.loc[ok, "y"]) ** 2)
        mse_b = np.mean((pred.loc[ok, b] - pred.loc[ok, "y"]) ** 2)
        rows.append({"against": b, "skill": m, "se": se, "ci_low": lo, "ci_high": hi,
                     "median": float(np.median(sc[f"skill_{b}"])) if len(sc) else np.nan,
                     "pooled_skill": float(1 - mse / mse_b) if mse_b > 0 else np.nan,
                     "p_t": p_t, "p_wilcoxon": p_w, "n_subjects": len(sc), "n_rows": int(ok.sum())})
    return pd.DataFrame(rows)


def _origins(n: int, min_train: int, step: int) -> list[tuple[int, int]]:
    return [(o, min(o + step, n)) for o in range(min_train, n, step)]


def _train_mask(day: np.ndarray, origin_day: int, gap: int) -> np.ndarray:
    return day < origin_day - gap


def evaluate(ds: Dataset, model, protocol: str = "within", *, name: str | None = None, min_train: int = 20,
             step: int = 5, gap: int = 0, keep_models: bool = True) -> Evaluation:
    """Fit and score ``model`` on ``ds`` under one protocol.

    Parameters
    ----------
    ds : Dataset
    model
        A model from :mod:`precisionwear.ml.models` or
        :class:`~precisionwear.ml.SequenceModel` (anything with ``features``,
        ``fit``, ``predict``, ``clone`` and, for ``hybrid``, ``personalize``).
    protocol : {"within", "loso", "hybrid"}
    min_train : int
        Rows of a subject before the first origin. They are never scored, in
        any protocol, so that all protocols are compared on the same rows.
    step : int
        Rows predicted per origin (refit frequency).
    gap : int
        Embargo in days between the last training target and the origin, for
        targets whose definition spans several days.

    Raises
    ------
    LeakageError
        If the dataset carries a target-day feature.
    ValueError
        For an idiographic model under ``loso`` or ``hybrid`` (it has nothing
        to say about a person it has not seen).
    """
    check_lags(ds.info)
    if protocol not in PROTOCOLS:
        raise ValueError(f"protocol must be one of {PROTOCOLS}, got {protocol!r}")
    if protocol != "within" and getattr(model, "idiographic", False):
        raise ValueError(f"an idiographic model cannot be evaluated by {protocol!r}: it is fitted per person")
    feats = model.features(ds)
    if not feats:
        raise ValueError("the model selects no features from this dataset")
    X, y, subj, day = ds.X[feats], ds.y, ds.subjects, ds.rows["day"].to_numpy()
    pred = np.full(len(y), np.nan)
    fold_id = np.full(len(y), -1)
    folds: list[Fold] = []
    for s in np.unique(subj):
        idx = np.flatnonzero(subj == s)
        origins = _origins(idx.size, min_train, step)
        if not origins:
            continue
        others = np.flatnonzero(subj != s)
        if protocol != "within":
            pooled = model.clone().fit(X.iloc[others], y[others], subj[others])
        for k, (a, b) in enumerate(origins):
            test = idx[a:b]
            own = idx[_train_mask(day[idx], day[idx[a]], gap)]
            if protocol == "within":
                m = model.clone().fit(X.iloc[own], y[own], subj[own])
            elif protocol == "hybrid":
                m = pooled.clone().personalize(X.iloc[own], y[own], subj[own]) if own.size else pooled
            else:
                m = pooled
            pred[test] = m.predict(X.iloc[test], subj[test])
            fold_id[test] = k
            if keep_models:
                folds.append(Fold(str(s), k, m, feats, test))
    if (fold_id < 0).all():
        raise ValueError(f"no subject has more than min_train={min_train} rows; lower it (session-level "
                         "targets have one row per session)")
    out = ds.rows.assign(fold=fold_id, y=y, pred=pred).join(ds.baselines)
    out = out[out.fold >= 0].reset_index(drop=True)
    return Evaluation(name=name or type(model).__name__, protocol=protocol, predictions=out, folds=folds)


def compare(a: Evaluation, b: Evaluation) -> pd.DataFrame:
    """Paired comparison of two evaluations on their common rows: skill of ``a`` relative to ``b``.

    Positive skill means ``a`` has lower MSE. One row; per-subject skills
    are in ``compare_scores``.
    """
    key = ["subject", "date"]
    m = a.predictions[key + ["y", "pred"]].merge(
        b.predictions[key + ["pred"]].rename(columns={"pred": "ref"}), on=key)
    out = summarise_skill(m, "pred", ["ref"]).drop(columns="against")
    out.insert(0, "reference", f"{b.name}/{b.protocol}")
    out.insert(0, "model", f"{a.name}/{a.protocol}")
    return out


def benchmark(ds: Dataset, models: Mapping[str, object], protocols: Sequence[str] = PROTOCOLS,
              **kw) -> tuple[pd.DataFrame, dict[tuple[str, str], Evaluation]]:
    """Every model under every protocol it supports; one summary table plus the evaluations."""
    evals, tables = {}, []
    for name, model in models.items():
        for p in protocols:
            if p != "within" and getattr(model, "idiographic", False):
                continue
            e = evaluate(ds, model, p, name=name, **kw)
            evals[(name, p)] = e
            tables.append(e.summary())
    return pd.concat(tables, ignore_index=True), evals
