"""Person-specific and multilevel dynamics of intensive longitudinal multimodal data.

Build per-person series on a regular grid (:func:`make_panel`, :func:`daily_table`),
fit person-specific VARs with temporal and contemporaneous networks, bootstrap
intervals, Granger-type tests and impulse responses (:func:`fit_var`), a
multilevel VAR(1) with group, person and between-person networks
(:func:`fit_mlvar`), and test hypothesised cross-modal lagged chains against
circular-shift surrogates (:func:`lagged_chain`).
"""
from ._common import (DataWarning, DynamicsError, InsufficientDataError, SmallSampleWarning,
                      UnstableVARWarning, lagged_design, partial_correlation, spectral_radius)
from .multilevel import MLVARResult, fit_mlvar
from .paths import ChainResult, lagged_chain
from .prepare import Panel, PersonSeries, daily_table, make_panel
from .var import (VARBootstrap, VARFit, bootstrap_var, fit_var, granger_tests, impulse_response,
                  select_order)

__all__ = [
    "ChainResult", "DataWarning", "DynamicsError", "InsufficientDataError", "MLVARResult", "Panel",
    "PersonSeries", "SmallSampleWarning", "UnstableVARWarning", "VARBootstrap", "VARFit", "bootstrap_var",
    "daily_table", "fit_mlvar", "fit_var", "granger_tests", "impulse_response", "lagged_chain",
    "lagged_design", "make_panel", "partial_correlation", "select_order", "spectral_radius",
]
