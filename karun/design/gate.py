"""Which analyses a study can support, and the gate every analysis passes through.

Each analysis declares the designs under which its question is meaningful and
the minimum data it needs. The gate refuses anything else *before* a number is
computed, because the failure mode being prevented is not a crash but a
plausible answer: fingerprinting one person reports 100% identification, a
slope variance from two people is the variance of two numbers, and a
between-person coupling estimated from three person-means is three points on
a scatter plot.

Refusal raises :class:`~karun.design.DesignError` with the reason.
``override=True`` turns the refusal into a :class:`DesignOverrideWarning` and
lets the analysis proceed; the analysis's own numerical safeguards still
apply, so an override cannot make an undefined quantity defined.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import pandas as pd

from ..core import Study
from ..errors import KarunWarning
from .designs import DESIGNS, DesignError, infer_design
from .shape import DataShape

PRECISION = frozenset({"precision", "precisiongroup", "casecontrol"})
MULTI_PERSON = frozenset({"precisiongroup", "casecontrol"})
# Test-retest analyses need repeated sessions, not dense sampling: a classic
# two-session study (classed ``group``) supports them, and the per-analysis
# minimums below still refuse one session per person.
RETEST = MULTI_PERSON | {"group"}


class DesignOverrideWarning(KarunWarning):
    """An analysis ran although the design gate refused it."""


@dataclass(frozen=True)
class Requirement:
    """What one analysis needs before its result means anything.

    ``min_subjects`` counts *eligible* subjects: those with at least
    ``min_sessions`` sessions (and, when ``needs_order``, a usable time order;
    when ``needs_phase``, at least two phases). Subjects that fall short are
    skipped by the analysis, and the check reports them.
    """
    name: str
    designs: frozenset[str]
    min_sessions: int
    min_subjects: int
    description: str
    min_arms: int = 0
    min_subjects_per_arm: int = 0
    needs_order: bool = False
    needs_phase: bool = False


CATALOGUE: dict[str, Requirement] = {}


def register(req: Requirement, *, replace: bool = False) -> Requirement:
    """Add an analysis to the catalogue (other subpackages declare theirs here)."""
    unknown = set(req.designs) - set(DESIGNS)
    if unknown:
        raise ValueError(f"{req.name}: unknown design(s) {sorted(unknown)}.")
    if req.name in CATALOGUE and not replace:
        raise ValueError(f"An analysis called {req.name!r} is already registered.")
    CATALOGUE[req.name] = req
    return req


for _r in (
    Requirement("reliability_curve", PRECISION, 4, 1,
                "Split-half reliability of a person's map against the number of sessions averaged."),
    Requirement("reliability_null", MULTI_PERSON, 4, 2,
                "Between-person permutation null for the reliability curve: do a person's own sessions "
                "reproduce their map better than other people's sessions do?"),
    Requirement("fingerprint", RETEST, 2, 2,
                "Identification of a person from one session among everybody's sessions."),
    Requirement("icc_curve", RETEST, 2, 3,
                "Test-retest ICC(2,1) of a k-session average, with subjects as targets."),
    Requirement("gtheory", PRECISION, 3, 1,
                "Generalizability theory: R_c (within-person change) always, R_1F (between-person "
                "differences) from two subjects on."),
    Requirement("iv_metrics", PRECISION, 3, 1,
                "Intraindividual variability: order-free dispersion and order-bearing succession metrics.",
                needs_order=True),
    Requirement("change_detection", PRECISION, 8, 1,
                "Constant vs linear drift vs step in one person's session series.", needs_order=True),
    Requirement("growth_curve", MULTI_PERSON, 3, 3,
                "Population trajectory across people (random intercept).", needs_order=True),
    Requirement("growth_random_slope", MULTI_PERSON, 3, 8,
                "Between-person variance of individual rates of change.", needs_order=True),
    Requirement("growth_by_arm", frozenset({"casecontrol"}), 3, 4,
                "Difference in average rate of change between arms.", min_arms=2, min_subjects_per_arm=2,
                needs_order=True),
    Requirement("state_trait", MULTI_PERSON, 3, 2,
                "Within-person (state) versus between-person (trait) share of a feature's variance."),
    Requirement("state_trait_error", MULTI_PERSON, 3, 2,
                "Trait, occasion-specific state and measurement error of a multi-item scale "
                "(latent state-trait decomposition)."),
    Requirement("session_planner", PRECISION, 4, 1,
                "Sessions needed to reach a target reliability, from the reliability curve."),
    Requirement("coupling", PRECISION, 5, 1,
                "Within-person coupling of two features by a person-mean-centred multilevel model."),
    Requirement("coupling_between", MULTI_PERSON, 5, 8,
                "Between-person effect of the person means; withheld below 8 people."),
    Requirement("coupling_random_slope", MULTI_PERSON, 5, 3,
                "Person-specific coupling slopes as a random effect."),
    Requirement("person_correlation", PRECISION, 5, 1,
                "Per-person rank correlation with Benjamini-Hochberg control across people."),
    Requirement("rm_correlation", PRECISION, 3, 1,
                "Repeated-measures correlation: one within-person slope shared by everybody."),
    Requirement("lagged_coupling", PRECISION, 6, 1,
                "Coupling of one feature at session t with another at t + k.", needs_order=True),
    Requirement("phase_moderation", PRECISION, 6, 1,
                "Whether within-person coupling differs between two phases.", needs_phase=True),
    Requirement("time_varying_coupling", PRECISION, 10, 1,
                "Within-person coupling as a smooth function of time (time-varying effect model).",
                needs_order=True),
    Requirement("interrupted_time_series", PRECISION, 8, 1,
                "Per-person segmented regression: change in level and in slope at the treatment switch, "
                "with autocorrelation-corrected standard errors.", needs_order=True, needs_phase=True),
    Requirement("multilevel_its", MULTI_PERSON, 8, 3,
                "Average change in level and slope at the switch across people (mixed model).",
                needs_order=True, needs_phase=True),
    Requirement("location_scale", PRECISION, 10, 1,
                "Heteroscedastic model of one feature: covariates on its mean and on its log within-person "
                "variance (does treatment change how much a person fluctuates?)."),
    Requirement("location_scale_random_scale", MULTI_PERSON, 10, 8,
                "Mixed-effects location-scale model: between-person variance of volatility and its correlation "
                "with the person's level."),
):
    register(_r)


@dataclass(frozen=True)
class Check:
    """The outcome of asking whether ``analysis`` can run. Truthy when it can."""
    analysis: str
    design: str
    ok: bool
    reason: str
    eligible: tuple[str, ...] = field(default_factory=tuple)
    skipped: tuple[str, ...] = field(default_factory=tuple)

    def __bool__(self) -> bool:
        return self.ok


def check(study: Study, analysis: str, *, shape: DataShape | None = None) -> Check:
    """Can ``analysis`` run on this study?

    The design is inferred from the whole study; the minimum-data rules are
    applied to ``shape``, which an analysis passes to describe the data it
    will actually use (only the sessions where both coupled features exist,
    say). Defaults to the shape of the whole study.
    """
    req = _requirement(analysis)
    try:
        inf = infer_design(study)
    except DesignError as e:
        return Check(analysis, "", False, str(e))
    shape = inf.shape if shape is None else shape
    d = inf.design
    if d.id not in req.designs:
        allowed = ", ".join(sorted(req.designs))
        return Check(analysis, d.id, False,
                     f"{analysis} is not defined for a {d.id!r} design ({inf.reason}). {req.description} "
                     f"It needs one of: {allowed}.")
    elig = shape.sessions >= req.min_sessions
    why = f"at least {req.min_sessions} sessions"
    if req.needs_order:
        elig &= shape.ordered.reindex(elig.index).fillna(False).astype(bool)
        why += " in a known time order (distinct session order or numeric session labels)"
    if req.needs_phase:
        elig &= shape.phases.reindex(elig.index).fillna(0) >= 2
        why += " spanning at least two phases"
    eligible = tuple(map(str, elig.index[elig]))
    skipped = tuple(map(str, elig.index[~elig]))
    if len(eligible) < req.min_subjects:
        return Check(analysis, d.id, False,
                     f"{analysis} needs {req.min_subjects} subject(s) with {why}; {len(eligible)} of "
                     f"{shape.n_subjects} qualify.", eligible, skipped)
    if req.min_arms:
        arms = shape.arms.reindex(list(eligible)).fillna("")
        sizes = arms[arms != ""].value_counts()
        if (sizes >= req.min_subjects_per_arm).sum() < req.min_arms:
            return Check(analysis, d.id, False,
                         f"{analysis} needs {req.min_arms} arms with at least {req.min_subjects_per_arm} "
                         f"eligible subjects each; found {dict(sizes) or 'none'}.", eligible, skipped)
    reason = f"{len(eligible)} eligible subject(s) under the {d.id!r} design"
    if skipped:
        reason += f"; skipped for lacking {why}: {_short(skipped)}"
    return Check(analysis, d.id, True, reason, eligible, skipped)


def require(study: Study, analysis: str, *, shape: DataShape | None = None, override: bool = False) -> Check:
    """:func:`check`, raising :class:`DesignError` on refusal (a warning with ``override``)."""
    c = check(study, analysis, shape=shape)
    if not c.ok:
        if not override:
            raise DesignError(c.reason)
        warnings.warn(f"Design gate overridden: {c.reason}", DesignOverrideWarning, stacklevel=3)
    return c


def available(study: Study) -> pd.DataFrame:
    """Every catalogued analysis, whether it can run on this study, and why (not)."""
    rows = []
    for name, req in CATALOGUE.items():
        c = check(study, name)
        rows.append(dict(analysis=name, ok=c.ok, design=c.design, reason=c.reason,
                         description=req.description))
    return pd.DataFrame(rows)


def _requirement(analysis: str) -> Requirement:
    try:
        return CATALOGUE[analysis]
    except KeyError:
        raise KeyError(f"No analysis called {analysis!r}; known: {', '.join(CATALOGUE)}.") from None


def _short(names: tuple[str, ...], n: int = 4) -> str:
    return ", ".join(names[:n]) + (f" and {len(names) - n} more" if len(names) > n else "")
