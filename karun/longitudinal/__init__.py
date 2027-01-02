"""Intensive-longitudinal analysis of any session-level source in a Study.

Reliability of a person's map and identification of people
(:func:`reliability_curve`, :func:`fingerprint`, :func:`icc_curve`), the
reliability of within-person change versus between-person differences
(:func:`gtheory`), mixed models with serially correlated residuals
(:func:`fit_mixed_ar`), intraindividual variability (:func:`iv_metrics`), whether
treatment, time or traits change how much people fluctuate (location-scale
models, :func:`location_scale`), change
detection (:func:`change_detection`), growth curves (:func:`growth_curve`),
the state/trait split of features (:func:`state_trait`), and of a multi-item scale into
trait, state and measurement error (:func:`state_trait_error`) and session planning
(:func:`plan_sessions`). Every analysis passes the design gate
(:mod:`karun.design`) first.
"""
from .change import change_detection
from .data import feature_wide, long_table, resolve_features, session_measures
from .growth import GrowthCurve, growth_curve
from .gtheory import GTheoryResult, gtheory
from .location_scale import (HeteroscedasticFit, LocationScale, MELSFit, fit_heteroscedastic, fit_mels,
                             location_scale)
from .mixed import NamedFit, fit_named
from .mixed_ar import ArMixedFit, fit_mixed_ar, lr_test
from .planner import SessionPlan, plan_sessions, sessions_for, spearman_brown
from .reliability import fingerprint, icc_curve, reliability_curve
from .state_trait import StateTrait, state_trait
from .state_trait_error import StateTraitError, state_trait_error
from .variability import ORDER_BEARING, ORDER_FREE, SessionGapWarning, iv_metrics

__all__ = [
    "ArMixedFit", "fit_mixed_ar", "lr_test",
    "HeteroscedasticFit", "LocationScale", "MELSFit", "fit_heteroscedastic", "fit_mels", "location_scale",
    "GTheoryResult", "GrowthCurve", "NamedFit", "ORDER_BEARING", "ORDER_FREE", "SessionGapWarning",
    "SessionPlan", "StateTrait", "change_detection", "feature_wide", "fingerprint", "fit_named", "growth_curve",
    "gtheory", "icc_curve", "iv_metrics", "long_table", "plan_sessions", "reliability_curve",
    "resolve_features", "session_measures", "sessions_for", "spearman_brown", "state_trait",
    "StateTraitError", "state_trait_error",
]
