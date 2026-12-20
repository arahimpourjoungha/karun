"""Predicting who responds to treatment from baseline data, without the change-score artefact.

One row per treated subject, so this is the smallest-data problem in a
study: a dozen or two people. Two traps are handled explicitly:

* **Regression to the mean.** A change score ``post - pre`` shares the
  measurement error of ``pre`` with negative sign, so the baseline level
  "predicts" change even when everyone responds identically. Here the
  outcome is the treatment-phase mean and the reference model already
  contains the baseline level (an ANCOVA): other predictors only get credit
  for what they add beyond it.
* **Optimistic small-n evaluation.** Leave-one-subject-out predictions are
  scored against the reference model's own LOSO predictions, and a
  permutation test (shuffling the residuals of ``post ~ pre`` across
  subjects and re-running the whole LOSO pipeline) gives the null
  distribution of that skill.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from .models import RIDGE_ALPHAS, _Prep, _ridge
from .panel import DESIGN, Panel

TREATED = f"{DESIGN}:treated"


def response_table(panel: Panel, outcome: str, *, predictors: Sequence[str] | None = None,
                   min_days: int = 5) -> pd.DataFrame:
    """Baseline-phase summaries and the treatment-phase outcome, one row per treated subject.

    Columns: subject, ``post`` (treatment-phase mean of ``outcome``),
    ``pre`` (baseline mean of ``outcome``), ``pre_sd`` (its baseline
    within-person SD) and ``base:<column>`` (baseline mean of every other
    predictor column), n_pre, n_post. Subjects with fewer than ``min_days``
    observed days in either phase are dropped.
    """
    if TREATED not in panel.data:
        raise ValueError("the panel has no treatment schedule (design:treated); is there an intervention phase?")
    if outcome not in panel.data:
        raise KeyError(f"unknown outcome {outcome!r}")
    cols = [c for c in (predictors or panel.variables)
            if c != outcome and not c.startswith(f"{DESIGN}:") and c not in panel.composites.get(outcome, [])]
    rows = []
    for s, g in panel.data.groupby("subject", sort=True):
        pre, post = g[g[TREATED] == 0], g[g[TREATED] == 1]
        n_pre, n_post = int(pre[outcome].notna().sum()), int(post[outcome].notna().sum())
        if n_pre < min_days or n_post < min_days:
            continue
        row = {"subject": s, "post": post[outcome].mean(), "pre": pre[outcome].mean(), "pre_sd": pre[outcome].std(),
               "n_pre": n_pre, "n_post": n_post}
        row.update({f"base:{c}": pre[c].mean() for c in cols})
        rows.append(row)
    if len(rows) < 4:
        raise ValueError(f"only {len(rows)} treated subjects with {min_days}+ days in both phases; "
                         "response prediction needs several")
    return pd.DataFrame(rows)


@dataclass
class ResponseEvaluation:
    """LOSO response predictions: ``predictions`` (subject, post, reference, model), ``skill`` of the model
    against the baseline-level-only reference, and its permutation ``p`` (one-sided, skill > 0)."""
    predictions: pd.DataFrame
    skill: float
    p: float
    null: np.ndarray


def _loso(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    out = np.empty(y.size)
    for i in range(y.size):
        tr = np.arange(y.size) != i
        prep = _Prep().fit(X[tr])
        Z = prep.transform(X[tr])
        out[i] = (_ridge(Z, y[tr], RIDGE_ALPHAS).predict(prep.transform(X[i:i + 1]))[0] if Z.shape[1]
                  else y[tr].mean())
    return out


def evaluate_response(table: pd.DataFrame, *, n_permutations: int = 200, seed: int = 0) -> ResponseEvaluation:
    """Does anything measured at baseline predict the treatment-phase outcome beyond its baseline level?

    Both models are ridge regressions fitted leave-one-subject-out: the
    reference on ``pre`` alone, the model on ``pre``, ``pre_sd`` and every
    ``base:*`` column. Skill is ``1 - SSE_model / SSE_reference``. Expect it
    to be near or below zero unless response heterogeneity is large and
    actually related to baseline measures; with 10-20 subjects, even a
    real moderator is hard to detect.
    """
    y = table["post"].to_numpy(float)
    feats = ["pre", "pre_sd"] + [c for c in table.columns if c.startswith("base:")]
    X = table[feats].to_numpy(float)
    X_ref = table[["pre"]].to_numpy(float)

    def skill(yv: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        ref, mod = _loso(X_ref, yv), _loso(X, yv)
        return 1.0 - np.sum((mod - yv) ** 2) / np.sum((ref - yv) ** 2), ref, mod

    s, ref, mod = skill(y)
    # Freedman-Lane: permute the residuals of post ~ pre, so the null keeps the
    # baseline-level relation and destroys only what the other predictors could add
    A = np.c_[np.ones(y.size), X_ref]
    fitted = A @ np.linalg.lstsq(A, y, rcond=None)[0]
    rng = np.random.default_rng(seed)
    null = np.array([skill(fitted + rng.permutation(y - fitted))[0] for _ in range(n_permutations)])
    p = float((1 + np.sum(null >= s)) / (1 + n_permutations))
    pred = pd.DataFrame({"subject": table["subject"], "post": y, "reference": ref, "model": mod})
    return ResponseEvaluation(predictions=pred, skill=float(s), p=p, null=null)
