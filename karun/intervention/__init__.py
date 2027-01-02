"""Intervention effects in dense-sampled single-case and multiple-baseline designs.

Each person contributes baseline sessions and then treatment sessions
(``sessions.phase``), with brain, behaviour, EMA and clinical measures. The
analyses here estimate within-person phase effects and keep in view the one
thing a two-phase design cannot do by itself: separate a treatment effect
from change over time.

effects     per-person Hedges' g with bootstrap CI and a permutation baseline
confound    design diagnostic, time-adjusted and within-phase checks, and the
            multilevel model that uses staggered switches to separate time
domains     effect sizes compared across domains; clinical pre/post apart
early       first treatment sessions against pseudo-switches in the baseline
tracking    cross-validated responsive features, their time course and lags
multiverse  one effect across every defensible pipeline
maps        treatment - baseline maps with a per-channel session rule
ddm         EZ-diffusion parameters per session as features
exgauss     ex-Gaussian RT parameters (mu, sigma, tau) per session as features
its         interrupted time series: change in level and slope at the switch,
            per person (autocorrelation-corrected) and across people
clinical    effect sizes as AUC, success-rate difference and NNT
"""
from ._common import TimeConfoundWarning, UnidentifiedEffectError
from .clinical import (EffectInterpretation, auc_mann_whitney, auc_to_d, auc_to_srd, d_to_auc, d_to_nnt,
                       effect_translation, interpret_effect, srd_to_nnt)
from .confound import (DesignDiagnostic, design_diagnostic, multilevel_phase_effect, order_adjusted_effects,
                       within_phase_trends)
from .ddm import CeilingWarning, ddm_features
from .exgauss import exgauss_features, fit_exgauss
from .domains import DEFAULT_DOMAINS, DomainComparison, clinical_change, domain_comparison
from .early import EarlyResponse, early_response
from .its import interrupted_time_series, multilevel_its, segmented_regression
from .effects import hedges_g, phase_effects
from .maps import PhaseMaps, phase_maps
from .multiverse import MultiverseResult, multiverse, options
from .tracking import ResponsiveSelection, response_lags, responsive_features, track_features

__all__ = [
    "CeilingWarning", "DEFAULT_DOMAINS", "DesignDiagnostic", "DomainComparison", "EarlyResponse",
    "EffectInterpretation", "auc_mann_whitney", "auc_to_d", "auc_to_srd", "d_to_auc", "d_to_nnt",
    "effect_translation", "interpret_effect", "interrupted_time_series", "multilevel_its", "segmented_regression",
    "srd_to_nnt",
    "MultiverseResult", "PhaseMaps", "ResponsiveSelection", "TimeConfoundWarning", "UnidentifiedEffectError",
    "clinical_change", "ddm_features", "design_diagnostic", "exgauss_features", "fit_exgauss",
    "domain_comparison", "early_response", "hedges_g",
    "multilevel_phase_effect", "multiverse", "options", "order_adjusted_effects", "phase_effects", "phase_maps",
    "response_lags", "responsive_features", "track_features", "within_phase_trends",
]
