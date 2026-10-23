"""Which modality carries predictive information: ablation and within-person permutation.

Two complementary questions, answered with subjects as the unit of inference:

:func:`modality_ablation`
    Refit without each modality (``drop``: what is lost if it is not
    collected) and with each modality added to the target's own history
    alone (``add``: what it contributes on its own beyond the target's past).
    Skill is ``1 - MSE_with / MSE_without`` per subject; positive means the
    modality helps. Refitting is the honest test of value, because a model
    trained with a modality may lean on it in ways it could have compensated
    for. With correlated modalities, ``drop`` understates and ``add``
    overstates a modality's unique value; report both.
:func:`permutation_importance`
    No refitting: shuffle a modality's features among a subject's own test
    days (the same permutation for all its columns, so their joint
    distribution and the person's level are kept, only the day-to-day
    alignment with the target is broken) and measure the loss. This is
    importance *to the fitted model*, not value to the forecasting problem.

``p_gain`` is a one-sided paired t test across subjects of "the modality
lowers the error" and ``q`` its Benjamini-Hochberg adjustment across
modalities; a modality is called informative only when ``q < 0.05``. A
modality whose inclusion significantly *raises* the error (noise features
in a small study) is not informative, and the two-sided ``p_t`` is kept to
show that case. Under a null study ``q`` should be large for every
modality; that is the false-importance check.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats
from wnirs.analysis import fdr_bh

from .dataset import HISTORY, Dataset
from .evaluate import Evaluation, evaluate, summarise_skill

KEY = ["subject", "date"]


def _paired(with_: Evaluation, without: Evaluation) -> pd.DataFrame:
    m = with_.predictions[KEY + ["y", "pred"]].merge(
        without.predictions[KEY + ["pred"]].rename(columns={"pred": "ref"}), on=KEY)
    return summarise_skill(m, "pred", ["ref"]).drop(columns="against")


def modality_ablation(ds: Dataset, model, protocol: str = "hybrid", *, modalities: Sequence[str] | None = None,
                      variants: Sequence[str] = ("drop", "add"), **eval_kw) -> pd.DataFrame:
    """Refit-based value of each modality, paired across subjects.

    Parameters
    ----------
    ds : Dataset
    model
        Any model accepted by :func:`~precisionwear.ml.evaluate`; it must
        select features by modality (not by explicit column list).
    protocol : str
        Evaluation protocol for every fit.
    modalities : sequence of str, optional
        Modalities to test; default every modality except ``oracle``. The
        target's own history (``history``) is tested by ``drop`` only, since
        it is the reference set of ``add``.
    variants : {"drop", "add"}

    Returns
    -------
    DataFrame
        variant, modality, n_features, skill (mean over subjects), se,
        ci_low, ci_high, median, pooled_skill, p_t, p_wilcoxon, q (BH across
        modalities within a variant, of the one-sided ``p_gain``), n_subjects, n_rows.
    """
    mods = [m for m in (modalities or ds.modalities) if m != "oracle"]
    base = ds.drop_modalities(["oracle"]) if "oracle" in ds.modalities else ds
    rows = []
    if "drop" in variants:
        full = evaluate(base, model, protocol, **eval_kw)
        for m in mods:
            reduced = base.drop_modalities([m])
            if not model.features(reduced):
                continue
            r = _paired(full, evaluate(reduced, model, protocol, **eval_kw))
            r.insert(0, "n_features", len(base.select(modalities=[m])))
            r.insert(0, "modality", m)
            r.insert(0, "variant", "drop")
            rows.append(r)
    if "add" in variants:
        if HISTORY not in base.modalities:
            raise ValueError("'add' needs the target's history as the reference set; the dataset has none")
        hist = evaluate(base.keep_modalities([HISTORY]), model, protocol, **eval_kw)
        for m in [m for m in mods if m != HISTORY]:
            r = _paired(evaluate(base.keep_modalities([HISTORY, m]), model, protocol, **eval_kw), hist)
            r.insert(0, "n_features", len(base.select(modalities=[m])))
            r.insert(0, "modality", m)
            r.insert(0, "variant", "add")
            rows.append(r)
    out = pd.concat(rows, ignore_index=True)
    out["p_gain"] = _one_sided(out["p_t"].to_numpy(float), out["skill"].to_numpy(float))
    out["q"] = np.nan
    for v, g in out.groupby("variant"):
        out.loc[g.index, "q"] = fdr_bh(g["p_gain"].to_numpy(float))
    return out


def _one_sided(p_two: np.ndarray, effect: np.ndarray) -> np.ndarray:
    """One-sided p for ``effect > 0`` from a two-sided t-test p."""
    return np.where(effect > 0, p_two / 2, 1 - p_two / 2)


def permutation_importance(ev: Evaluation, ds: Dataset, *, groups: str = "modality", n_repeats: int = 5,
                           seed: int = 0) -> pd.DataFrame:
    """Loss when one feature group is shuffled within each subject's test days.

    Parameters
    ----------
    ev : Evaluation
        Evaluated with ``keep_models=True`` on ``ds``.
    ds : Dataset
    groups : {"modality", "source", "feature"}
        Columns shuffled together.
    n_repeats : int

    Returns
    -------
    DataFrame
        group, importance (mean over subjects of ``MSE_shuffled / MSE - 1``),
        se, ci_low, ci_high, p_t, p_gain (one-sided, importance > 0), q, n_subjects.
        Only groups the model uses.
    """
    if not ev.folds:
        raise ValueError("the evaluation kept no fitted models; run evaluate(..., keep_models=True)")
    used = sorted(set().union(*[f.features for f in ev.folds]))
    info = ds.info.set_index("feature").loc[used].reset_index()
    key = info["feature"] if groups == "feature" else info[groups]
    rng = np.random.default_rng(seed)
    subj = ds.subjects
    test_rows = np.concatenate([f.test for f in ev.folds])
    by_subject = {s: test_rows[subj[test_rows] == s] for s in np.unique(subj[test_rows])}

    def mse_by_subject(X: pd.DataFrame) -> pd.Series:
        pred = np.full(len(ds), np.nan)
        for f in ev.folds:
            pred[f.test] = f.model.predict(X.iloc[f.test][f.features], subj[f.test])
        e = pd.Series((pred[test_rows] - ds.y[test_rows]) ** 2)
        return e.groupby(subj[test_rows]).mean()

    ref = mse_by_subject(ds.X)
    rows = []
    for g, cols in info.groupby(key)["feature"]:
        cols = list(cols)
        ratios = []
        for _ in range(n_repeats):
            Xp = ds.X.copy()
            for idx in by_subject.values():
                perm = rng.permutation(idx)
                Xp.iloc[idx, Xp.columns.get_indexer(cols)] = ds.X.iloc[perm][cols].to_numpy()
            ratios.append(mse_by_subject(Xp) / ref - 1.0)
        imp = pd.concat(ratios, axis=1).mean(axis=1).to_numpy()
        se = imp.std(ddof=1) / np.sqrt(imp.size) if imp.size > 1 else np.nan
        h = stats.t.ppf(0.975, imp.size - 1) * se if imp.size > 1 else np.nan
        p = float(stats.ttest_1samp(imp, 0.0).pvalue) if imp.size > 1 and imp.std() > 0 else np.nan
        rows.append({"group": g, "n_features": len(cols), "importance": float(imp.mean()), "se": se,
                     "ci_low": imp.mean() - h, "ci_high": imp.mean() + h, "p_t": p, "n_subjects": imp.size})
    out = pd.DataFrame(rows)
    out["p_gain"] = _one_sided(out["p_t"].to_numpy(float), out["importance"].to_numpy(float))
    out["q"] = fdr_bh(out["p_gain"].to_numpy(float))
    return out.sort_values("importance", ascending=False).reset_index(drop=True)
