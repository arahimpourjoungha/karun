"""Simulation-based power and design planning for dense-sampling multimodal studies.

How many people, how many sessions, and how should the treatment switches be
scheduled? :func:`power_analysis` answers by simulation with
:mod:`precisionwear.simulate`: it plants a :class:`Scenario` (effects in
within-person SD units) in many studies of each :class:`Design` cell, runs
the package's own estimators on them through small adapters, and reports
power, the false-positive rate of the same design with no effect, bias,
interval coverage and how often the design gate refused to answer.
:func:`minimum_design` searches a grid for the cheapest adequate design and
:func:`plot_power` draws power curves. :mod:`~precisionwear.planning.analytic`
holds closed-form approximations to compare with.

>>> from precisionwear import planning as pl
>>> sc = pl.Scenario(treatment=0.5, drift=0.05)
>>> res = pl.power_analysis(sc, pl.design_grid(n_subjects=[10, 20], n_sessions=20),
...                         "phase_period", n_rep=100, n_jobs=-1)        # doctest: +SKIP
>>> res.table[["n_subjects", "power", "fpr", "bias", "verdict"]]          # doctest: +SKIP

The design question this makes visible: with a common switch session
(``schedule='blocked'``) a free time course absorbs the treatment effect, so
the period model refuses, and models that assume a shape for the drift are
biased by however much the real drift departs from it, at any sample size.
Staggered switches identify the effect.
"""
from .adapters import ADAPTERS, Adapter, AnalysisSettings, Estimate, get_adapter, register_adapter
from .analytic import analytic, coupling_power, phase_power, rc_expected
from .generate import Generated, ema_attenuation, generate, study_config
from .plot import plot_power
from .power import PowerResult, default_cost, minimum_design, power_analysis, replicate_seed
from .scenario import Design, Scenario, design_grid

__all__ = [
    "ADAPTERS", "Adapter", "AnalysisSettings", "Design", "Estimate", "Generated", "PowerResult", "Scenario",
    "analytic", "coupling_power", "default_cost", "design_grid", "ema_attenuation", "generate", "get_adapter",
    "minimum_design", "phase_power", "plot_power", "power_analysis", "rc_expected", "register_adapter",
    "replicate_seed", "study_config",
]
