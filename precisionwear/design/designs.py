"""The five study designs, and how a study's shape determines which one it is.

Two independent questions decide a design: how many SESSIONS each person
contributes (one, or many), and how many PEOPLE there are (one, many, or many
split into arms). That gives five designs rather than three, and the pair that
is easiest to conflate is ``precision`` and ``precisiongroup``: both are dense
sampling, but only the second has other people in it, and every analysis that
contrasts one person with another (fingerprinting, between-person reliability,
growth-curve slope variance) exists only there.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import pandas as pd

from ..core import Study
from ..errors import PrecisionwearError
from .shape import DataShape, shape_of

DENSE_MIN_SESSIONS = 3


class DesignError(PrecisionwearError, ValueError):
    """The study's design cannot support what was asked of it."""


@dataclass(frozen=True)
class Design:
    """One study design and the minimum data that makes it a valid description.

    ``min_sessions`` is per subject and ``min_subjects`` counts subjects that
    meet it; ``max_subjects`` is 1 for the single-person designs.
    """
    id: str
    name: str
    people: Literal["one", "many", "arms"]
    sessions: Literal["one", "many"]
    min_subjects: int
    min_sessions: int
    description: str
    max_subjects: int | None = None
    min_arms: int = 0
    min_subjects_per_arm: int = 0


DESIGNS: dict[str, Design] = {d.id: d for d in (
    Design("session", "Single session", "one", "one", 1, 1, max_subjects=1, description=(
        "One person, one recording. Supports first-level description of that recording only: there is no "
        "repetition, so nothing about reliability, change or coupling over time can be estimated.")),
    Design("precision", "Precision, one person", "one", "many", 1, DENSE_MIN_SESSIONS, max_subjects=1,
           description=(
               "One person, many sessions. Asks what is true of this person: how reliable their map is, whether "
               "it drifts or shifts, how variable they are, whether their own measures move together. Anything "
               "that compares people (fingerprinting, between-person reliability, growth-curve slope variance) "
               "is undefined.")),
    Design("precisiongroup", "Precision, several people", "many", "many", 2, DENSE_MIN_SESSIONS, description=(
        "Several people, many sessions each. Every within-person analysis runs inside each person, and the "
        "between-person analyses (fingerprinting, ICC, R_1F) become defined because there are other people "
        "to compare against.")),
    Design("group", "Group", "many", "one", 2, 1, description=(
        "Many people, one session each (or too few to model within-person variation). Each person is one "
        "observation; within-person change and coupling are confounded with measurement error and are not "
        "offered. When people have two or more sessions (a test-retest study), fingerprinting and the ICC "
        "curve are offered, since they need repetition rather than dense sampling.")),
    Design("casecontrol", "Case-control precision", "arms", "many", 4, DENSE_MIN_SESSIONS, min_arms=2,
           min_subjects_per_arm=2, description=(
               "Two or more arms (for example patients and controls) of densely sampled people. Everything the "
               "precisiongroup design supports, plus comparisons between arms, which need at least two people "
               "per arm so that there is within-arm variation to compare against.")),
)}


@dataclass(frozen=True)
class DesignInference:
    """Which design a study is, and the evidence for it."""
    design: Design
    shape: DataShape
    declared: bool
    reason: str
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def id(self) -> str:
        return self.design.id


def get_design(design_id: str) -> Design:
    try:
        return DESIGNS[design_id]
    except KeyError:
        raise DesignError(f"Unknown design {design_id!r}; choose one of {', '.join(DESIGNS)}.") from None


def infer_design(study: Study) -> DesignInference:
    """The design this study's data support.

    A design declared in ``study.meta["design"]`` is honoured when the data
    meet its minimums (a dense multi-arm study may legitimately be analysed as
    ``precisiongroup``), and refused with :class:`DesignError` when they do
    not. Otherwise the design is read off the data:

    * one subject: ``precision`` with at least 3 sessions, else ``session``;
    * several subjects whose median session count is below 3: ``group``
      (a couple of visits each cannot separate within-person change from
      measurement error);
    * otherwise ``casecontrol`` when participants carry at least two arms of
      at least two densely sampled people, else ``precisiongroup``.
    """
    shape = shape_of(study)
    if shape.n_subjects == 0:
        raise DesignError("The study holds no sessions, features or maps, so it has no design yet.")
    declared = study.meta.get("design")
    if declared is not None:
        d = get_design(str(declared))
        problems = design_problems(d, shape)
        if problems:
            raise DesignError(f"The study declares design {d.id!r}, but " + " ".join(problems))
        return DesignInference(d, shape, True, "declared in study.meta['design'] and satisfied by the data")

    n_subj = shape.n_subjects
    n_sess = shape.sessions
    if n_subj == 1:
        k = int(n_sess.iloc[0])
        if k >= DENSE_MIN_SESSIONS:
            return DesignInference(DESIGNS["precision"], shape, False, f"one subject with {k} sessions")
        note = (f"one subject with {k} session(s); {DENSE_MIN_SESSIONS} or more would make it a precision "
                "design",)
        return DesignInference(DESIGNS["session"], shape, False, "one subject, too few sessions to be dense",
                               note)
    median = float(n_sess.median())
    if median < DENSE_MIN_SESSIONS:
        return DesignInference(DESIGNS["group"], shape, False,
                               f"{n_subj} subjects with a median of {median:g} session(s) each")
    reason = f"{n_subj} subjects with a median of {median:g} sessions each"
    arms = shape.arm_sizes(DENSE_MIN_SESSIONS)
    cc = DESIGNS["casecontrol"]
    if len(arms) >= 2:
        if (arms >= cc.min_subjects_per_arm).sum() >= cc.min_arms:
            return DesignInference(cc, shape, False, f"{reason}, in arms {_fmt_counts(arms)}")
        return DesignInference(DESIGNS["precisiongroup"], shape, False, reason,
                               (f"participants define arms {_fmt_counts(arms)}, but case-control needs at least "
                                f"{cc.min_subjects_per_arm} densely sampled people in each of "
                                f"{cc.min_arms} arms",))
    return DesignInference(DESIGNS["precisiongroup"], shape, False, reason)


def design_problems(d: Design, shape: DataShape) -> list[str]:
    """Plain-language reasons the data fall short of design ``d`` (empty when they do not)."""
    out = []
    dense = int((shape.sessions >= d.min_sessions).sum())
    if d.max_subjects is not None and shape.n_subjects > d.max_subjects:
        out.append(f"{d.name} has one person and the data have {shape.n_subjects}.")
    if dense < d.min_subjects:
        out.append(f"{d.name} needs {d.min_subjects} subject(s) with at least {d.min_sessions} session(s); "
                   f"the data have {dense}.")
    if d.min_arms:
        arms = shape.arm_sizes(d.min_sessions)
        if (arms >= d.min_subjects_per_arm).sum() < d.min_arms:
            out.append(f"{d.name} needs {d.min_arms} arms with at least {d.min_subjects_per_arm} people each "
                       f"(from participants['group']); found {_fmt_counts(arms) or 'none'}.")
    return out


def designs_table() -> pd.DataFrame:
    """The catalogue of designs, one row each."""
    return pd.DataFrame([dict(id=d.id, name=d.name, people=d.people, sessions=d.sessions,
                              min_subjects=d.min_subjects, min_sessions=d.min_sessions, min_arms=d.min_arms,
                              description=d.description) for d in DESIGNS.values()])


def _fmt_counts(s: pd.Series) -> str:
    return ", ".join(f"{k}: {v}" for k, v in s.items())
