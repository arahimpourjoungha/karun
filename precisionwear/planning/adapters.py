"""Adapters: how the planner calls each of the package's estimators and scores the result.

An :class:`Adapter` runs one analysis on a simulated study and returns an
:class:`Estimate` on the scenario's scale, says what the planted value of
its estimand is (``truth``), and what the matching no-effect scenario is
(``null``: the same design and every nuisance -- drift, heterogeneity,
missing data -- with only the tested effect removed), from which the
false-positive rate is estimated. A design-gate refusal
(:class:`~precisionwear.design.DesignError`, including
:class:`~precisionwear.intervention.UnidentifiedEffectError`) is recorded as
such, not as a failure to reject: a refused analysis has no power, it has no
answer.

New estimators are added with :func:`register_adapter`. ``run`` receives the
:class:`~precisionwear.planning.generate.Generated` study and an
:class:`AnalysisSettings`. Adapters are passed to worker processes by
reference, so define their functions at module level of an importable module.

Built-in adapters
-----------------
phase_period, phase_linear, phase_period_ar1
    :func:`~precisionwear.intervention.multilevel_phase_effect` with a free
    time course (identified only by staggering) or a linear one; the last
    with AR(1) occasion residuals (``residual="ar1"``).
order_adjusted
    :func:`~precisionwear.intervention.order_adjusted_effects` (linear time
    covariate) per person, combined across people by the summary-statistics
    approach (one-sample t test of the per-person estimates; Holmes & Friston
    1998), which stays valid when the effect differs between people.
prepost
    The unadjusted treatment - baseline difference of
    :func:`~precisionwear.intervention.phase_effects`, combined the same way:
    the naive comparator.
coupling
    Within-person slope of :func:`~precisionwear.coupling.coupling`, region on
    the session-day EMA mean.
change_detection
    :func:`~precisionwear.longitudinal.change_detection` per person; the
    "power" is the share of people whose change is detected (the per-person
    false-positive rate under the null); the estimate is the mean fitted
    step, which the search over split points inflates (a winner's curse).
gtheory_rc
    R_c over all channels from :func:`~precisionwear.longitudinal.gtheory`:
    a precision target (bias, empirical SE), no test. The planted value is
    the R_c of the noise-free maps actually generated (every effect
    included), which is what the estimator aims at.
fingerprint
    Identification accuracy and its permutation p from
    :func:`~precisionwear.longitudinal.fingerprint`; the null removes every
    stable person difference.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy import stats

from ..design import DesignError
from ..errors import PrecisionwearWarning
from ..simulate.study import FNIRS_ACTIVATION
from .generate import EMA_MEASURE, Generated, ema_attenuation
from .scenario import Scenario


@dataclass
class AnalysisSettings:
    """Run-time settings shared by every adapter.

    ``fast`` lowers permutation counts (199 instead of the package defaults),
    which coarsens each p value to steps of 0.005 but leaves the rejection
    rate at alpha = 0.05 essentially unchanged.
    """
    alpha: float = 0.05
    fast: bool = False
    seed: int = 0

    def n_perm(self, full: int) -> int:
        return 199 if self.fast else full


@dataclass
class Estimate:
    """One analysis of one simulated study, on the scenario's scale.

    ``reject`` is 0/1 for a single test, or a share in [0, 1] when the
    analysis tests every person separately (``change_detection``); NaN
    when the analysis has no test. ``warned`` records a
    :class:`~precisionwear.intervention.TimeConfoundWarning` or other
    package warning about the design.
    """
    estimate: float = np.nan
    se: float = np.nan
    lo: float = np.nan
    hi: float = np.nan
    p: float = np.nan
    reject: float = np.nan
    refused: bool = False
    failed: bool = False
    warned: bool = False
    reason: str = ""
    extra: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Adapter:
    """How to run, score and null one analysis.

    Parameters
    ----------
    name : str
    run : callable
        ``run(generated, settings) -> Estimate``.
    truth : callable
        ``truth(generated) -> float``: the planted value of the estimand on
        the scale ``run`` reports (NaN when there is none).
    null : callable or None
        ``null(scenario) -> Scenario``: the scenario without the tested
        effect; None when the analysis has no null (a precision target).
    effect : str
        The :class:`~precisionwear.planning.Scenario` field that is the
        tested effect (for plots and :func:`minimum_design`).
    needs_treatment : bool
        Whether the design must schedule a treatment switch.
    description : str
    """
    name: str
    run: Callable[[Generated, AnalysisSettings], Estimate]
    truth: Callable[[Generated], float]
    null: Callable[[Scenario], Scenario] | None
    effect: str
    needs_treatment: bool = False
    description: str = ""


ADAPTERS: dict[str, Adapter] = {}


def register_adapter(adapter: Adapter, *, replace: bool = False) -> Adapter:
    """Make an analysis available to :func:`~precisionwear.planning.power_analysis` by name."""
    if adapter.name in ADAPTERS and not replace:
        raise ValueError(f"An adapter called {adapter.name!r} is already registered.")
    ADAPTERS[adapter.name] = adapter
    return adapter


def get_adapter(analysis: str | Adapter) -> Adapter:
    if isinstance(analysis, Adapter):
        return analysis
    try:
        return ADAPTERS[analysis]
    except KeyError:
        raise KeyError(f"No adapter called {analysis!r}; known: {', '.join(ADAPTERS)}.") from None


def run_adapter(adapter: Adapter, gen: Generated, settings: AnalysisSettings) -> Estimate:
    """Run ``adapter`` and turn refusals, failures and design warnings into fields of the Estimate."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            est = adapter.run(gen, settings)
        except DesignError as e:
            est = Estimate(refused=True, reason=str(e).split(". ")[0])
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as e:
            est = Estimate(failed=True, reason=f"{type(e).__name__}: {str(e).split('. ')[0]}")
    est.warned = est.warned or any(issubclass(w.category, PrecisionwearWarning) for w in caught)
    return est


# ---- helpers ------------------------------------------------------------------------------------------

def wald(estimate: float, se: float, df: float, alpha: float) -> Estimate:
    """Two-sided t test and interval from an estimate, its SE and df."""
    if not (np.isfinite(estimate) and np.isfinite(se) and se > 0 and df > 0):
        return Estimate(estimate=estimate, se=se, failed=True, reason="no finite standard error")
    t = estimate / se
    p = float(2 * stats.t.sf(abs(t), df))
    h = float(stats.t.ppf(1 - alpha / 2, df)) * se
    return Estimate(estimate=estimate, se=se, lo=estimate - h, hi=estimate + h, p=p, reject=float(p < alpha))


def summary_statistics(values: np.ndarray, alpha: float) -> Estimate:
    """Group-level test of per-person estimates: their mean, its SE and a one-sample t test."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if v.size < 2:
        return Estimate(failed=True, reason=f"{v.size} person-level estimate(s)")
    est = wald(float(v.mean()), float(v.std(ddof=1) / np.sqrt(v.size)), v.size - 1, alpha)
    est.extra["n_persons"] = int(v.size)
    return est


def _feature(gen: Generated) -> list[str]:
    return [gen.scenario.feature]


def _treatment_truth(gen: Generated) -> float:
    s = gen.scenario
    return s.treatment * s.responder_rate


def _no_treatment(s: Scenario) -> Scenario:
    return s.with_(treatment=0.0, treatment_sd=0.0)


# ---- intervention ---------------------------------------------------------------------------------------

def _phase(time_model: str, residual: str = "iid"):
    def run(gen: Generated, st: AnalysisSettings) -> Estimate:
        from ..intervention import multilevel_phase_effect
        r = multilevel_phase_effect(gen.study, measures=_feature(gen), time_model=time_model,
                                    residual=residual).iloc[0]
        if not np.isfinite(r["estimate"]):
            return Estimate(failed=True, reason="treatment collinear with the time terms or fit failed")
        est = wald(r["estimate"] / gen.unit, r["se"] / gen.unit, r["df"], st.alpha)
        est.extra["effect_sd"] = r["effect_sd"]
        return est
    run.__name__ = run.__qualname__ = f"phase_{time_model}" + ("" if residual == "iid" else f"_{residual}")
    return run


phase_period = _phase("period")
phase_linear = _phase("linear")
phase_period_ar1 = _phase("period", "ar1")


def order_adjusted(gen: Generated, st: AnalysisSettings) -> Estimate:
    from ..intervention import order_adjusted_effects
    r = order_adjusted_effects(gen.study, measures=_feature(gen))
    return summary_statistics(r["estimate"].to_numpy() / gen.unit, st.alpha)


def prepost(gen: Generated, st: AnalysisSettings) -> Estimate:
    from ..intervention import phase_effects
    r = phase_effects(gen.study, measures=_feature(gen), n_boot=0, n_perm=0, rng=st.seed)
    return summary_statistics(r["difference"].to_numpy() / gen.unit, st.alpha)


# ---- coupling -----------------------------------------------------------------------------------------

def coupling_within(gen: Generated, st: AnalysisSettings) -> Estimate:
    from ..coupling import coupling
    r = coupling(gen.study, f"fnirs:{gen.scenario.feature}", f"ema:{EMA_MEASURE}").table.iloc[0]
    n = int(r["n_subjects"])
    df = n - 1 if r["random_slope"] else max(int(r["n_obs"]) - n - 1, 1)
    est = wald(r["beta_within"] / gen.unit, r["se_within"] / gen.unit, df, st.alpha)
    est.p, est.reject = float(r["p_within"]), float(r["p_within"] < st.alpha)
    return est


def _coupling_truth(gen: Generated) -> float:
    return gen.scenario.coupling * ema_attenuation(gen.scenario, gen.design)


# ---- change, reliability, identification ------------------------------------------------------------------

def change(gen: Generated, st: AnalysisSettings) -> Estimate:
    from ..longitudinal import change_detection
    r = change_detection(gen.study, f"fnirs:{gen.scenario.feature}", n_perm=st.n_perm(2000), alpha=st.alpha,
                         rng=st.seed)
    size = r["step_size"].to_numpy(float) / gen.unit
    return Estimate(estimate=float(np.nanmean(size)), reject=float(r["detected"].mean()),
                    extra={"n_persons": len(r)})


def _change_truth(gen: Generated) -> float:
    return gen.scenario.change_size if gen.scenario.change_prob == 1 else np.nan


def gtheory_rc(gen: Generated, st: AnalysisSettings) -> Estimate:
    from ..longitudinal import gtheory
    g = gtheory(gen.study, ("fnirs", gen.scenario.task, FNIRS_ACTIVATION), rng=st.seed)
    return Estimate(estimate=g.Rc, extra={"Rc_single": g.Rc_single, "R1F": g.R1F})


def _rc_truth(gen: Generated) -> float:
    return float(gen.truth.reliability.loc["realised", "Rc"])


def fingerprint(gen: Generated, st: AnalysisSettings) -> Estimate:
    from ..longitudinal import fingerprint as fp
    f = fp(gen.study, ("fnirs", gen.scenario.task, FNIRS_ACTIVATION), n_perm=st.n_perm(1000), rng=st.seed)
    return Estimate(estimate=float(f.id_accuracy), p=float(f.pval), reject=float(f.pval < st.alpha),
                    extra={"chance": float(np.mean(f.chance)) if np.size(f.chance) else np.nan})


def _no_coupling(s: Scenario) -> Scenario:
    return s.with_(coupling=0.0, coupling_sd=0.0)


def _no_change(s: Scenario) -> Scenario:
    return s.with_(change_size=0.0)


def _no_fingerprint(s: Scenario) -> Scenario:
    return s.with_(variance={**s.variance, "var_person": 0.0, "var_person_channel": 0.0})


def _nan(gen: Generated) -> float:
    return np.nan


for _a in (
    Adapter("phase_period", phase_period, _treatment_truth, _no_treatment, "treatment", True,
            "Multilevel phase effect, free (period) time course: the stepped-wedge model."),
    Adapter("phase_period_ar1", phase_period_ar1, _treatment_truth, _no_treatment, "treatment", True,
            "Multilevel phase effect, period time course, AR(1) occasion residuals within person."),
    Adapter("phase_linear", phase_linear, _treatment_truth, _no_treatment, "treatment", True,
            "Multilevel phase effect with a linear time trend."),
    Adapter("order_adjusted", order_adjusted, _treatment_truth, _no_treatment, "treatment", True,
            "Per-person phase effect adjusted for linear time, combined across people."),
    Adapter("prepost", prepost, _treatment_truth, _no_treatment, "treatment", True,
            "Unadjusted per-person treatment - baseline difference, combined across people."),
    Adapter("coupling", coupling_within, _coupling_truth, _no_coupling,
            "coupling", False, "Within-person coupling of the region with the session-day EMA mean."),
    Adapter("change_detection", change, _change_truth, _no_change, "change_size", False,
            "Per-person change detection; power is the share of people whose change is detected."),
    Adapter("gtheory_rc", gtheory_rc, _rc_truth, None, "variance", False,
            "R_c of the activation map over all channels (precision target, no test)."),
    Adapter("fingerprint", fingerprint, _nan, _no_fingerprint, "variance", False,
            "Identification accuracy of people from one session's map."),
):
    register_adapter(_a)
