"""Idiographic and pooled forecasting models for small-n longitudinal data.

Every model follows the same small protocol used by :func:`~karun.ml.evaluate`:

``features(ds)``
    The dataset columns the model uses.
``fit(X, y, subjects)`` / ``predict(X, subjects)``
    ``X`` is the selected feature frame (NaN allowed); ``subjects`` labels
    each row. Imputation and standardisation are fitted on the training rows
    only, inside ``fit``.
``personalize(X, y, subjects)``
    For the hybrid protocol: adapt a pooled fit to one person's past
    without refitting the population part.
``idiographic``
    True if one model is fitted per person (no pooling at all).

Which features each model sees is its definition, not a detail: an
idiographic model regresses on a person's raw lagged values (its intercept
is that person's level); a pooled model sees each predictor split into its
within-person deviation and the person's running mean, so that the
within-person (dynamic) and between-person (trait) associations get separate
coefficients instead of one blend of the two.
"""
from __future__ import annotations

import copy
import warnings
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd

from ..errors import require_extra
from .dataset import HISTORY, Dataset, parse_feature

IDIOGRAPHIC_KINDS = ("value", "missing", "known")
POOLED_KINDS = ("within", "between", "missing", "age", "known")
RIDGE_ALPHAS = tuple(np.logspace(-2, 4, 25))
PERSONAL_ALPHAS = tuple(np.logspace(0, 5, 21))


class _Prep:
    """Mean imputation then standardisation with training statistics; drops constant columns."""

    def fit(self, X: np.ndarray) -> "_Prep":
        with np.errstate(invalid="ignore"):
            mu = np.nanmean(np.where(np.isfinite(X), X, np.nan), axis=0) if len(X) else np.zeros(X.shape[1])
        mu = np.where(np.isfinite(mu), mu, 0.0)
        Z = np.where(np.isfinite(X), X, mu)
        sd = Z.std(axis=0)
        self.keep = sd > 1e-12
        self.mu, self.sd = mu[self.keep], sd[self.keep]
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = X[:, self.keep]
        return (np.where(np.isfinite(X), X, self.mu) - self.mu) / self.sd


def _ridge(X: np.ndarray, y: np.ndarray, alphas: Sequence[float], fit_intercept: bool = True):
    require_extra("sklearn", "ml", "The forecasting models")
    from sklearn.linear_model import RidgeCV
    return RidgeCV(alphas=alphas, fit_intercept=fit_intercept).fit(X, y)


def _enet(X: np.ndarray, y: np.ndarray, l1_ratio: Sequence[float], folds: int):
    """Elastic net with forward-chaining CV. Coordinate descent often stops just short of its tolerance at
    the weakest penalties on a few dozen rows; those penalties are not the ones selected, so the
    convergence warnings are silenced rather than reported for every fold."""
    require_extra("sklearn", "ml", "The forecasting models")
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import ElasticNetCV
    from sklearn.model_selection import TimeSeriesSplit
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return ElasticNetCV(l1_ratio=list(l1_ratio), cv=TimeSeriesSplit(min(folds, len(y) - 1)),
                            alphas=30, max_iter=5000).fit(X, y)


def _between_filter(ds: Dataset, feats: list[str], between: str) -> list[str]:
    """Keep person-mean (between) features of ``all`` sources, only the ``target``'s, or ``none``."""
    if between == "all":
        return feats
    if between not in ("target", "none"):
        raise ValueError(f"between must be 'all', 'target' or 'none', got {between!r}")
    info = ds.info.set_index("feature")
    keep_target = between == "target"
    return [f for f in feats if info.loc[f, "kind"] != "between"
            or (keep_target and info.loc[f, "modality"] == HISTORY)]


@dataclass
class _Selected:
    """Feature selection shared by the linear models."""
    kinds: tuple[str, ...]
    modalities: tuple[str, ...] | None = None
    max_lag: int | None = None
    columns: tuple[str, ...] | None = None

    def features(self, ds: Dataset) -> list[str]:
        if self.columns is not None:
            return [c for c in self.columns if c in ds.X]
        return _between_filter(ds, ds.select(kinds=self.kinds, modalities=self.modalities, max_lag=self.max_lag),
                               getattr(self, "between", "all"))

    def clone(self):
        return copy.deepcopy(self)


@dataclass
class IdiographicLinear(_Selected):
    """One penalised linear model per person, on that person's past only.

    ``method="ridge"`` picks the penalty by efficient leave-one-out (fast
    and stable with 20-60 rows); ``"enet"`` by forward-chaining CV inside the
    training window, which also selects variables but needs more rows to be
    stable. With more features than training days, ridge's shrinkage towards
    the person's mean is what keeps this model from being worse than the
    person-mean baseline; it is not a defect that most coefficients end up
    near zero.
    """
    kinds: tuple[str, ...] = IDIOGRAPHIC_KINDS
    method: str = "ridge"
    alphas: tuple[float, ...] = RIDGE_ALPHAS
    l1_ratio: tuple[float, ...] = (0.2, 0.5, 0.9)
    cv_folds: int = 3
    idiographic: bool = field(default=True, init=False)

    def fit(self, X: pd.DataFrame, y: np.ndarray, subjects: np.ndarray) -> "IdiographicLinear":
        self.fits_ = {}
        for s in np.unique(subjects):
            m = subjects == s
            prep = _Prep().fit(X.to_numpy(float)[m])
            Z = prep.transform(X.to_numpy(float)[m])
            if Z.shape[1] == 0 or m.sum() < 3:
                self.fits_[s] = (prep, None, float(np.mean(y[m])))
                continue
            est = _ridge(Z, y[m], self.alphas) if self.method == "ridge" else \
                _enet(Z, y[m], self.l1_ratio, self.cv_folds)
            self.fits_[s] = (prep, est, float(np.mean(y[m])))
        return self

    def predict(self, X: pd.DataFrame, subjects: np.ndarray) -> np.ndarray:
        out = np.full(len(X), np.nan)
        A = X.to_numpy(float)
        for s in np.unique(subjects):
            if s not in self.fits_:
                raise ValueError(f"idiographic model has no fit for subject {s!r}; it cannot predict new people")
            m = subjects == s
            prep, est, mean = self.fits_[s]
            out[m] = mean if est is None else est.predict(prep.transform(A[m]))
        return out


class _Pooled(_Selected):
    """Pooled fitting plus a shrunken person-specific correction for the hybrid protocol."""
    shrinkage: float = 10.0
    personal: tuple[str, ...] = ()

    def personalize(self, X: pd.DataFrame, y: np.ndarray, subjects: np.ndarray) -> "_Pooled":
        """Fit each person's deviation from the pooled model on their own past.

        Two parts, both shrunk towards the pooled model:

        * an intercept, the mean residual shrunk by ``n / (n + shrinkage)``
          (a random-intercept correction);
        * slopes on the within-person features of the ``personal``
          modalities (default the target's own history), a ridge fit to the
          residuals whose penalty is chosen by leave-one-out on the person's
          rows. This is ridge regression with the prior mean at the pooled
          coefficients: with few rows, or no person-specific signal, it stays
          at the pooled dynamics; with many it moves to the person's own (an
          AR coefficient that differs between people is the typical case).
        """
        r = y - self.predict(X, subjects, personal=False)
        subjects = np.asarray(subjects)
        off = pd.Series(r).groupby(subjects).agg(["sum", "count"])
        self.offsets_ = (off["sum"] / (off["count"] + self.shrinkage)).to_dict()
        cols = [c for c in X.columns if parse_feature(c)["modality"] in self.personal
                and parse_feature(c)["kind"] == "within"]
        self.slopes_ = {}
        if cols:
            for s in np.unique(subjects):
                m = subjects == s
                if m.sum() < 8:
                    continue
                A = X.loc[m, cols].to_numpy(float)
                prep = _Prep().fit(A)
                Z = prep.transform(A)
                if Z.shape[1]:
                    est = _ridge(Z, r[m] - self.offsets_[s], PERSONAL_ALPHAS, fit_intercept=False)
                    self.slopes_[s] = (cols, prep, est)
        return self

    def _personal(self, X: pd.DataFrame, subjects: np.ndarray) -> np.ndarray:
        offs = getattr(self, "offsets_", {})
        out = np.array([offs.get(s, 0.0) for s in subjects], float)
        for s, (cols, prep, est) in getattr(self, "slopes_", {}).items():
            m = np.asarray(subjects) == s
            if m.any():
                out[m] += est.predict(prep.transform(X.loc[m, cols].to_numpy(float)))
        return out


@dataclass
class PooledLinear(_Pooled):
    """Ridge on within-person deviations plus person running means, pooled over people.

    The within-person deviation of a predictor and its person mean enter as
    separate columns, so the model can learn that, say, a high-stress *day*
    lowers tomorrow's mood while high-stress *people* differ in level for
    other reasons. Both are causal (expanding) statistics, so a held-out
    person is handled without knowing their future.

    ``between="target"`` (default) keeps only the target's own running mean
    as a between-person predictor. Between-person coefficients are
    identified by the number of *people*, not rows: with 10-20 subjects, one
    person-mean column per predictor overfits the between-person part and
    is what makes a pooled model worse than the person-mean baseline on a
    new subject. ``"all"`` restores them, ``"none"`` drops them.
    """
    kinds: tuple[str, ...] = POOLED_KINDS
    between: str = "target"
    alphas: tuple[float, ...] = RIDGE_ALPHAS
    shrinkage: float = 10.0
    personal: tuple[str, ...] = ()
    idiographic: bool = field(default=False, init=False)

    def fit(self, X: pd.DataFrame, y: np.ndarray, subjects: np.ndarray) -> "PooledLinear":
        self.prep_ = _Prep().fit(X.to_numpy(float))
        self.est_ = _ridge(self.prep_.transform(X.to_numpy(float)), y, self.alphas)
        self.offsets_ = {}
        return self

    def predict(self, X: pd.DataFrame, subjects: np.ndarray, personal: bool = True) -> np.ndarray:
        p = self.est_.predict(self.prep_.transform(X.to_numpy(float)))
        return p + self._personal(X, subjects) if personal else p


@dataclass
class PooledBoosting(_Pooled):
    """Histogram gradient boosting on the same within/between features, pooled over people.

    Captures non-linear and interaction effects (a stressful day matters more
    after a short night) that a linear model misses, at the cost of needing
    hundreds of pooled rows; it handles missing values natively. Small,
    strongly regularised settings by default: a dense-sampling study has
    hundreds, not hundreds of thousands, of rows.
    """
    kinds: tuple[str, ...] = POOLED_KINDS
    between: str = "target"
    max_iter: int = 150
    learning_rate: float = 0.05
    max_leaf_nodes: int = 8
    min_samples_leaf: int = 20
    l2_regularization: float = 1.0
    shrinkage: float = 10.0
    personal: tuple[str, ...] = ()
    seed: int = 0
    idiographic: bool = field(default=False, init=False)

    def fit(self, X: pd.DataFrame, y: np.ndarray, subjects: np.ndarray) -> "PooledBoosting":
        require_extra("sklearn", "ml", "PooledBoosting")
        from sklearn.ensemble import HistGradientBoostingRegressor
        self.est_ = HistGradientBoostingRegressor(
            max_iter=self.max_iter, learning_rate=self.learning_rate, max_leaf_nodes=self.max_leaf_nodes,
            min_samples_leaf=self.min_samples_leaf, l2_regularization=self.l2_regularization,
            early_stopping=False, random_state=self.seed).fit(X.to_numpy(float), y)
        self.offsets_ = {}
        return self

    def predict(self, X: pd.DataFrame, subjects: np.ndarray, personal: bool = True) -> np.ndarray:
        p = self.est_.predict(X.to_numpy(float))
        return p + self._personal(X, subjects) if personal else p
