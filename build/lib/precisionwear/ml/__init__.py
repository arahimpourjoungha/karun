"""Multimodal, person-level, longitudinal forecasting that is honest about small data.

A dense-sampling study gives each person tens of days, not thousands of
samples, so this module is built around three disciplines:

1. **No leakage by construction.** :func:`make_dataset` builds every
   predictor from days strictly before the target day, with person-level
   statistics computed on expanding windows; :class:`Dataset` refuses a
   predictor with a lag below one day, :func:`audit_leakage` screens for
   features that behave like a copy of the target.
2. **Strong baselines.** Every forecast is scored against persistence,
   the person's running mean and the person's running AR(1), with subjects
   as the unit of inference (:func:`evaluate`), under rolling-origin
   (``within``), leave-one-subject-out (``loso``) and pooled-plus-personal
   (``hybrid``) protocols that score identical rows.
3. **A known ceiling.** On simulated studies :func:`oracle_dataset` adds the
   true conditional expectation of tomorrow's latent state, so learned skill
   can be read against what was planted.

Pipeline::

    panel = daily_panel(study).composite("ema:stress", {"ema:stressed": 1, "ema:relaxed": -1})
    ds = make_dataset(panel, "ema:stress", lags=2)
    ev = evaluate(ds, PooledLinear(), "hybrid")
    ev.summary()                                   # skill vs persistence / person mean / AR(1)
    modality_ablation(ds, PooledLinear(), "hybrid")

Day-level aggregation is done here (:func:`daily_panel`) rather than through
:mod:`precisionwear.align`, which places streams on the *session* time base;
forecasting needs a regular day grid with explicit gaps.
"""
from .dataset import (BASELINES, HISTORY, Dataset, LeakageError, LeakageWarning, audit_leakage, check_lags,
                      feature_info, make_dataset, parse_feature)
from .evaluate import PROTOCOLS, Evaluation, Fold, benchmark, compare, evaluate, subject_scores, summarise_skill
from .importance import modality_ablation, permutation_importance
from .models import IdiographicLinear, PooledBoosting, PooledLinear
from .net import SequenceModel
from .oracle import ORACLE, expected_states, oracle_dataset
from .panel import Panel, daily_panel
from .response import ResponseEvaluation, evaluate_response, response_table

__all__ = [
    "BASELINES", "Dataset", "Evaluation", "Fold", "HISTORY", "IdiographicLinear", "LeakageError",
    "LeakageWarning", "ORACLE", "PROTOCOLS", "Panel", "PooledBoosting", "PooledLinear", "ResponseEvaluation",
    "SequenceModel", "audit_leakage", "benchmark", "check_lags", "compare", "daily_panel", "evaluate",
    "evaluate_response", "expected_states", "feature_info", "make_dataset", "modality_ablation",
    "oracle_dataset", "parse_feature", "permutation_importance", "response_table", "subject_scores",
    "summarise_skill",
]
