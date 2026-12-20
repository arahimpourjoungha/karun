"""Missing data in dense-sampled studies: diagnostics and MNAR sensitivity analysis.

diagnostics   one row per scheduled occasion (:func:`session_occasions`,
              :func:`prompt_occasions`, :func:`attach_phase`); compliance and
              longest gaps (:func:`compliance_summary`); a within-person test
              of whether missingness depends on time, phase or the previous
              observed value (:func:`missingness_diagnostics`)
sensitivity   delta-adjusted multiple imputation with Rubin's rules and the
              tipping point (:func:`delta_adjusted_mi`, :func:`rubin_pool`)

The diagnostic says whether the observed values are a biased sample; the
sensitivity analysis says how biased they would have to be to change a
conclusion. Neither can establish that data are missing at random.
"""
from .diagnostics import (MissingnessDiagnostic, attach_phase, compliance_summary, missingness_diagnostics,
                          prompt_occasions, session_occasions)
from .sensitivity import DeltaSensitivity, delta_adjusted_mi, impute_mar, rubin_pool, tipping_points

__all__ = [
    "DeltaSensitivity", "MissingnessDiagnostic", "attach_phase", "compliance_summary", "delta_adjusted_mi",
    "impute_mar", "missingness_diagnostics", "prompt_occasions", "rubin_pool", "session_occasions",
    "tipping_points",
]
