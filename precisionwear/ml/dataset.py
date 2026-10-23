"""Forecasting datasets with lagged predictors only, and the baselines every model must beat.

A row is a (subject, target day) pair on which the target was observed. Every
predictor is built from days strictly before the target day, and every
person-level statistic (the person mean used for within-person centring, the
person mean baseline, the AR(1) baseline) is an *expanding* statistic over
those past days. Nothing is standardised, imputed or averaged over the whole
series here; models do that inside each training fold. That is what makes
the dataset safe to hand to any split, and it is checked: :class:`Dataset`
refuses a feature whose declared lag is below one day, and
:func:`audit_leakage` looks for features that behave like a copy of the target
whatever lag they claim.

Feature names are ``<source>[<spec>]`` with ``spec`` one of

=============  ==========================================================  ==========
spec           meaning                                                     kind
=============  ==========================================================  ==========
``lag<l>``     value ``l`` days before the target day                      value
``lag<l>,wp``  that value minus the person's expanding mean (within)       within
``pmean``      the person's expanding mean up to the day before (between)  between
``missing``    1 if the value one day before is missing                    missing
``last``       last value observed before the target day (session cols)    value
``last,wp``    that value minus the person's expanding mean                within
``age``        days since the modality was last observed                   age
``known``      a schedule quantity for the target day (design columns)     known
=============  ==========================================================  ==========

The target's own past enters under modality ``history`` so that "the target's
history" and "the target's modality" can be ablated separately.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, replace
from typing import Sequence

import numpy as np
import pandas as pd

from .panel import Panel

HISTORY = "history"
BASELINES = ("persistence", "person_mean", "ar1")
INFO_COLUMNS = ["feature", "source", "modality", "kind", "lag"]


class LeakageError(ValueError):
    """A predictor would carry information from the target day (or later)."""


class LeakageWarning(UserWarning):
    """A predictor behaves like the target itself, whatever lag it declares."""


@dataclass
class Dataset:
    """Predictors, target and causal baselines for one forecasting problem.

    Attributes
    ----------
    X : DataFrame
        Features (NaN where unobserved), one row per entry of ``rows``.
    y : ndarray
        The target on the target day.
    rows : DataFrame
        ``subject``, ``date``, ``day`` of each target, sorted by subject then day.
    info : DataFrame
        One row per feature: feature, source, modality, kind, lag (days
        between the most recent source day and the target day; 0 only for
        ``known`` schedule features).
    baselines : DataFrame
        ``persistence`` (last observed target), ``person_mean`` (mean of all
        earlier targets) and ``ar1`` (person-specific AR(1) fitted to all
        earlier targets), each computed from that subject's past only.
    target : str
    """
    X: pd.DataFrame
    y: np.ndarray
    rows: pd.DataFrame
    info: pd.DataFrame
    baselines: pd.DataFrame
    target: str

    def __post_init__(self) -> None:
        check_lags(self.info)
        if list(self.X.columns) != list(self.info["feature"]):
            raise ValueError("X columns and info rows must list the same features in the same order")
        if not (len(self.X) == len(self.y) == len(self.rows) == len(self.baselines)):
            raise ValueError("X, y, rows and baselines must have one entry per row")

    @property
    def subjects(self) -> np.ndarray:
        return self.rows["subject"].to_numpy()

    @property
    def modalities(self) -> list[str]:
        return sorted(self.info["modality"].unique())

    def __len__(self) -> int:
        return len(self.y)

    def select(self, kinds: Sequence[str] | None = None, modalities: Sequence[str] | None = None,
               max_lag: int | None = None) -> list[str]:
        """Feature names of the given kinds and modalities, up to ``max_lag`` days back."""
        m = pd.Series(True, index=self.info.index)
        if kinds is not None:
            m &= self.info["kind"].isin(kinds)
        if modalities is not None:
            m &= self.info["modality"].isin(modalities)
        if max_lag is not None:
            m &= self.info["lag"] <= max_lag
        return list(self.info.loc[m, "feature"])

    def _subset(self, keep: pd.Series) -> "Dataset":
        info = self.info[keep.to_numpy()].reset_index(drop=True)
        return replace(self, X=self.X[list(info["feature"])], info=info)

    def drop_modalities(self, modalities: Sequence[str]) -> "Dataset":
        unknown = set(modalities) - set(self.modalities)
        if unknown:
            raise KeyError(f"unknown modalities {sorted(unknown)}; have {self.modalities}")
        return self._subset(~self.info["modality"].isin(modalities))

    def keep_modalities(self, modalities: Sequence[str]) -> "Dataset":
        return self._subset(self.info["modality"].isin(modalities))

    def add_feature(self, name: str, values: np.ndarray, *, modality: str, lag: int,
                    kind: str = "value", source: str | None = None) -> "Dataset":
        """A copy with one more predictor; refused if its lag is below one day.

        ``lag`` is the number of days between the latest day the values
        depend on and the target day. Declaring it honestly is the caller's
        responsibility; :func:`audit_leakage` catches some dishonest
        declarations but no check can catch them all.
        """
        if name in self.X:
            raise ValueError(f"feature {name!r} already exists")
        info = pd.concat([self.info, pd.DataFrame([{"feature": name, "source": source or name,
                                                    "modality": modality, "kind": kind, "lag": int(lag)}])],
                         ignore_index=True)
        check_lags(info)
        return replace(self, X=self.X.assign(**{name: np.asarray(values, float)}), info=info)


def check_lags(info: pd.DataFrame) -> None:
    """Raise :class:`LeakageError` for any non-schedule feature with a lag below one day."""
    bad = info[(info["kind"] != "known") & (info["lag"] < 1)]
    if len(bad):
        raise LeakageError(
            f"feature(s) {list(bad['feature'])} use data from the target day itself (lag < 1). A forecast "
            "made before the target day cannot see them, so a model trained with them reports skill it will "
            "never have; only schedule quantities fixed in advance (kind 'known') may have lag 0")
    known = info[info["kind"] == "known"]
    if len(known) and (known["lag"] < 0).any():
        raise LeakageError("known (schedule) features cannot come from after the target day")


# ---- per-subject causal statistics ---------------------------------------------------------------------

def _expanding_mean_before(v: np.ndarray) -> np.ndarray:
    """Mean of v[0..t-1] over finite values, for each t (NaN when none)."""
    f = np.isfinite(v)
    s = np.r_[0.0, np.cumsum(np.where(f, v, 0.0))][:-1]
    n = np.r_[0, np.cumsum(f)][:-1]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, s / np.maximum(n, 1), np.nan)


def _last_before(v: np.ndarray, day: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Last finite value strictly before each position, and its age in days."""
    f = np.isfinite(v)
    idx = np.where(f, np.arange(v.size), -1)
    idx = np.maximum.accumulate(idx)
    prev = np.r_[-1, idx[:-1]]
    val = np.where(prev >= 0, v[np.maximum(prev, 0)], np.nan)
    age = np.where(prev >= 0, day - day[np.maximum(prev, 0)], np.nan).astype(float)
    return val, age


def _baselines(y: np.ndarray, min_pairs: int) -> np.ndarray:
    """Persistence, person mean and AR(1) forecasts of each position from earlier observations only.

    The AR(1) runs over the sequence of observed values (for a daily target
    almost every pair is one day apart; for a session target it is session to
    session): ``m + phi (last - m)`` with ``m`` the mean of earlier values and
    ``phi`` the least-squares slope of consecutive deviations, clipped to
    [-1, 1]. It needs ``min_pairs`` earlier pairs; before that it falls back
    to the person mean, which is what a person-specific AR(1) shrinks to.
    """
    out = np.full((y.size, 3), np.nan)
    obs = np.flatnonzero(np.isfinite(y))
    vals = y[obs]
    for t in range(y.size):
        past = vals[obs < t]
        if past.size == 0:
            continue
        m = past.mean()
        last = past[-1]
        phi = np.nan
        if past.size - 1 >= min_pairs:
            a, b = past[:-1] - m, past[1:] - m
            den = float(a @ a)
            phi = float(np.clip(a @ b / den, -1, 1)) if den > 0 else 0.0
        out[t] = (last, m, m + phi * (last - m) if np.isfinite(phi) else m)
    return out


def _lagged(v: np.ndarray, lag: int) -> np.ndarray:
    return np.r_[np.full(lag, np.nan), v[:-lag]] if lag < v.size else np.full(v.size, np.nan)


def _subject_features(g: pd.DataFrame, dense: list[str], sparse: dict[str, list[str]], known: list[str],
                      target: str, target_dense: bool, lags: Sequence[int]) -> dict[str, np.ndarray]:
    day = g["day"].to_numpy()
    out: dict[str, np.ndarray] = {}

    def dense_block(col: str, name: str) -> None:
        v = g[col].to_numpy(float)
        pm = _expanding_mean_before(v)
        for lag in lags:
            x = _lagged(v, lag)
            out[f"{name}[lag{lag}]"] = x
            out[f"{name}[lag{lag},wp]"] = x - pm
        out[f"{name}[pmean]"] = pm
        out[f"{name}[missing]"] = (~np.isfinite(_lagged(v, 1))).astype(float)

    def sparse_block(col: str, name: str) -> np.ndarray:
        v = g[col].to_numpy(float)
        last, age = _last_before(v, day)
        pm = _expanding_mean_before(v)
        out[f"{name}[last]"] = last
        out[f"{name}[last,wp]"] = last - pm
        out[f"{name}[pmean]"] = pm
        return age

    for c in dense:
        dense_block(c, c)
    for modality, cols in sparse.items():
        ages = np.vstack([sparse_block(c, c) for c in cols])
        age = np.where(np.isfinite(ages).any(0), np.nanmin(np.where(np.isfinite(ages), ages, np.inf), 0), np.nan)
        out[f"{modality}[age]"] = age
        out[f"{modality}[missing]"] = (~np.isfinite(age)).astype(float)
    for c in known:
        out[f"{c}[known]"] = g[c].to_numpy(float)
    if target_dense:
        dense_block(target, f"{HISTORY}:{target}")
    else:
        age = sparse_block(target, f"{HISTORY}:{target}")
        out[f"{HISTORY}:{target}[age]"] = age
    return out


def parse_feature(name: str) -> dict:
    """Source, modality, kind and lag of a feature from its ``source[spec]`` name.

    The modality is the source's ``modality:`` prefix (``history`` for the
    target's own past); a ``spec`` without a ``lag<l>`` counts as lag 1
    (last value before the target day) except ``known`` (lag 0).
    """
    if not name.endswith("]") or "[" not in name:
        raise ValueError(f"feature name {name!r} is not of the form 'source[spec]'")
    source, spec = name[:-1].split("[", 1)
    modality = HISTORY if source.startswith(f"{HISTORY}:") else source.split(":", 1)[0]
    head = spec.split(",")[0]
    kind = ("within" if spec.endswith(",wp") else "between" if spec == "pmean" else
            "missing" if spec == "missing" else "age" if spec == "age" else
            "known" if spec == "known" else "value")
    lag = int(head[3:]) if head.startswith("lag") else 0 if kind == "known" else 1
    return {"feature": name, "source": source, "modality": modality, "kind": kind, "lag": lag}


def feature_info(names: Sequence[str]) -> pd.DataFrame:
    return pd.DataFrame([parse_feature(f) for f in names], columns=INFO_COLUMNS)


def make_dataset(panel: Panel, target: str, *, lags: int | Sequence[int] = 2,
                 predictors: Sequence[str] | None = None, exclude: Sequence[str] = (),
                 min_history: int = 5, min_ar_pairs: int = 5) -> Dataset:
    """Build the lagged forecasting dataset for ``target``.

    Parameters
    ----------
    panel : Panel
        From :func:`~precisionwear.ml.daily_panel` (optionally with a
        :meth:`~Panel.composite` target added).
    target : str
        Panel column to forecast: a daily one (next-day EMA mood or stress)
        or a session one (the next session's brain feature). Rows are the days
        on which it was observed.
    lags : int or sequence of int
        Day lags of ``daily`` columns: ``2`` means days t-1 and t-2. Every lag
        must be at least 1; a lag of 0 is the target day and is refused.
    predictors : sequence of str, optional
        Panel columns to use (default all except the target and its
        components). ``design:*`` columns are schedule information for the
        target day and are included unless excluded.
    exclude : sequence of str
        Panel columns not to use.
    min_history : int
        Rows with fewer earlier observed targets are dropped: the baselines
        (and any person-level statistic) are undefined or meaningless there.
    min_ar_pairs : int
        Earlier consecutive pairs the AR(1) baseline needs before it departs
        from the person mean.

    Raises
    ------
    LeakageError
        For a lag below 1.
    """
    lags = list(range(1, lags + 1)) if isinstance(lags, (int, np.integer)) else sorted(set(int(l) for l in lags))
    if not lags:
        raise ValueError("at least one lag is needed")
    if min(lags) < 1:
        raise LeakageError(f"lag {min(lags)} uses the target day; lags must be at least 1 day")
    cols = panel.columns.set_index("column")
    if target not in cols.index:
        raise KeyError(f"target {target!r} is not a panel column; have {panel.variables}")
    if cols.loc[target, "sampling"] == "known":
        raise ValueError(f"{target!r} is a schedule column, not something to forecast")
    drop = {target, *panel.composites.get(target, []), *exclude}
    use = [c for c in (panel.variables if predictors is None else predictors) if c not in drop]
    unknown = [c for c in use if c not in cols.index]
    if unknown:
        raise KeyError(f"unknown predictor column(s) {unknown}")
    sampling = cols.loc[use, "sampling"]
    dense = [c for c in use if sampling[c] == "daily"]
    known = [c for c in use if sampling[c] == "known"]
    sparse: dict[str, list[str]] = {}
    for c in use:
        if sampling[c] == "session":
            sparse.setdefault(cols.loc[c, "modality"], []).append(c)
    target_dense = cols.loc[target, "sampling"] == "daily"

    X_parts, y_parts, row_parts, base_parts = [], [], [], []
    for subject, g in panel.data.groupby("subject", sort=True):
        g = g.sort_values("day")
        y = g[target].to_numpy(float)
        feats = _subject_features(g, dense, sparse, known, target, target_dense, lags)
        base = _baselines(y, min_ar_pairs)
        n_before = np.r_[0, np.cumsum(np.isfinite(y))[:-1]]
        keep = np.isfinite(y) & (n_before >= min_history)
        if not keep.any():
            continue
        X_parts.append(pd.DataFrame(feats).loc[keep])
        y_parts.append(y[keep])
        row_parts.append(g.loc[keep, ["subject", "date", "day"]])
        base_parts.append(pd.DataFrame(base[keep], columns=list(BASELINES)))
    if not X_parts:
        raise ValueError(f"no subject has more than {min_history} observations of {target!r}")
    X = pd.concat(X_parts, ignore_index=True)
    X = X.loc[:, X.notna().any()]
    info = feature_info(list(X.columns))
    return Dataset(X=X, y=np.concatenate(y_parts), rows=pd.concat(row_parts, ignore_index=True),
                   info=info, baselines=pd.concat(base_parts, ignore_index=True), target=target)


# ---- leakage audit -------------------------------------------------------------------------------------

def _within(v: np.ndarray, subjects: np.ndarray) -> np.ndarray:
    s = pd.Series(v)
    return (s - s.groupby(subjects).transform("mean")).to_numpy()


def audit_leakage(ds: Dataset, *, threshold: float = 0.9, warn: bool = True) -> pd.DataFrame:
    """Flag features that track the target more closely than any past value should.

    A genuinely lagged predictor of a noisy daily outcome rarely correlates
    with it above ~0.6 within person; a same-day copy, a rescaled copy or a
    feature computed with the target folded in typically exceeds 0.9. For
    each feature this reports the within-person correlation with the target
    and the fraction of rows where it equals the target exactly, and flags
    those above ``threshold`` (or equal on more than half of rows). The
    target's own lag-1 correlation is reported alongside as the reference: a
    feature cannot plausibly know more about tomorrow than tomorrow's
    nearest past does by a wide margin unless the planted process says so.

    This is a screen, not a proof. A leak through a weak, noisy channel will
    pass it; the structural check (:func:`check_lags`) and an oracle ceiling
    (:func:`~precisionwear.ml.oracle_dataset`) are the other two defences.
    """
    subj = ds.subjects
    yw = _within(ds.y, subj)
    rows = []
    ref = np.nan
    lag1 = f"{HISTORY}:{ds.target}[lag1]"
    for f in ds.X.columns:
        x = ds.X[f].to_numpy(float)
        ok = np.isfinite(x)
        if ok.sum() < 5:
            continue
        xw = _within(np.where(ok, x, np.nan), subj)
        good = ok & np.isfinite(xw)
        sx, sy = xw[good].std(), yw[good].std()
        r = float(np.mean((xw[good] - xw[good].mean()) * (yw[good] - yw[good].mean())) / (sx * sy)) \
            if sx > 0 and sy > 0 else 0.0
        equal = float(np.mean(np.isclose(x[ok], ds.y[ok])))
        if f == lag1:
            ref = r
        rows.append({"feature": f, "r_within": r, "equal_fraction": equal})
    out = pd.DataFrame(rows, columns=["feature", "r_within", "equal_fraction"])
    out["reference_lag1_r"] = ref
    out["flagged"] = (out["r_within"].abs() >= threshold) | (out["equal_fraction"] > 0.5)
    out = out.merge(ds.info[["feature", "modality", "kind", "lag"]], on="feature", how="left")
    if warn and out["flagged"].any():
        warnings.warn(f"feature(s) {list(out.loc[out.flagged, 'feature'])} track the target like a same-day "
                      f"copy (|r| >= {threshold} within person); check how they were computed",
                      LeakageWarning, stacklevel=2)
    return out.sort_values("r_within", key=np.abs, ascending=False).reset_index(drop=True)
