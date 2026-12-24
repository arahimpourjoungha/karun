"""The analyses the GUI offers, each a thin call into the package plus a table and a figure.

Every analysis is described by a :class:`Spec` (what it needs, which design
gate entries govern it) and run by :func:`run`, which returns a
:class:`Result` whether the analysis succeeded or was refused. The gate is
the package's: nothing here decides what a design can support; a refusal
arrives as the package's :class:`~karun.design.DesignError` and is
kept, verbatim, as the result's ``error``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd

from ..core import Study
from ..design import Check, check
from . import figures as F
from .session import Message, capture

SESSION_COLUMNS = ("subject", "session", "start", "phase", "order")


@dataclass
class Result:
    """One analysis run: its parameters, tables, figures and every message the package gave."""
    id: int
    analysis: str
    title: str
    params: dict
    design: str = ""
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    figures: list[bytes] = field(default_factory=list)
    summary: list[str] = field(default_factory=list)
    messages: list[Message] = field(default_factory=list)
    error: Message | None = None

    @property
    def ok(self) -> bool:
        return self.error is None

    def heading(self) -> str:
        args = ", ".join(f"{k}={_fmt(v)}" for k, v in self.params.items())
        return f"{self.id}. {self.title} ({args})"


def _fmt(v: Any) -> str:
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(map(str, v)) + "]"
    return str(v)


@dataclass(frozen=True)
class Spec:
    """An analysis on offer.

    ``needs`` names the inputs the app asks for: ``map`` (a map key),
    ``feature`` (one feature), ``pair`` (two features), ``features`` (several)
    or ``variables`` (several features or daily streams). ``gate`` lists the
    design-gate catalogue entries that govern it (empty when the analysis
    checks its own preconditions).
    """
    key: str
    title: str
    group: str
    needs: str
    gate: tuple[str, ...]
    description: str
    runner: Callable[[Study, dict], "Output"] = field(repr=False, compare=False, default=None)


@dataclass
class Output:
    tables: dict[str, pd.DataFrame]
    figures: list = field(default_factory=list)
    summary: list[str] = field(default_factory=list)
    messages: list[Message] = field(default_factory=list)


# ---- what can be chosen -------------------------------------------------------------------------------------

def map_label(key: tuple[str, str, str]) -> str:
    return " / ".join(key)


def map_key(label: str) -> tuple[str, str, str]:
    parts = tuple(p.strip() for p in label.split(" / "))
    if len(parts) != 3:
        raise ValueError(f"not a map label: {label!r}")
    return parts


def map_choices(study: Study) -> list[str]:
    return [map_label(k) for k in sorted(study.maps)]


def feature_choices(study: Study) -> list[str]:
    """Every ``modality:measure`` with at least one value, as :meth:`Study.wide` names them."""
    if not len(study.features):
        return []
    return sorted((study.features["modality"] + ":" + study.features["measure"]).unique())


def stream_choices(study: Study) -> list[str]:
    if not len(study.streams):
        return []
    return sorted((study.streams["modality"] + ":" + study.streams["measure"]).unique())


def pick(options: list[str], *preferred: str, exclude: tuple[str, ...] = ()) -> int:
    """Index of the first option containing a preferred fragment (in order of preference), else 0."""
    for frag in preferred:
        for i, o in enumerate(options):
            if frag in o and o not in exclude:
                return i
    return 0


def gate(study: Study, key: str) -> list[Check]:
    """The design gate's verdict on every catalogue entry the analysis depends on."""
    return [check(study, name) for name in SPECS[key].gate]


# ---- runners --------------------------------------------------------------------------------------------------

def _reliability(study: Study, p: dict) -> Output:
    from ..longitudinal import reliability_curve
    t = reliability_curve(study, map_key(p["map"]), n_iter=int(p["n_iter"]), rng=int(p["seed"]))
    last = t[t["k"] == t.groupby("subject")["k"].transform("max")]
    return Output({"reliability curve": t}, [F.reliability_figure(t)],
                  [f"Mean similarity at each subject's largest k: {last['r'].mean():.3f} "
                   f"({len(last)} subjects)."])


def _fingerprint(study: Study, p: dict) -> Output:
    from ..longitudinal import fingerprint
    fp = fingerprint(study, map_key(p["map"]), n_perm=int(p["n_perm"]), rng=int(p["seed"]))
    row = pd.DataFrame([{"id_accuracy": fp.id_accuracy, "chance": fp.chance, "p_perm": fp.pval,
                         "mean_within": fp.mean_within, "mean_between": fp.mean_between,
                         "separation": fp.separation, "n_compared": fp.n_compared}])
    return Output({"fingerprint": row}, [F.fingerprint_figure(fp)],
                  [f"Identification accuracy {fp.id_accuracy:.1%} against chance {fp.chance:.1%} "
                   f"(permutation p = {fp.pval:.3g})."])


def _gtheory(study: Study, p: dict) -> Output:
    from ..longitudinal import gtheory
    g = gtheory(study, map_key(p["map"]))
    coefs = pd.DataFrame([{"Rc": g.Rc, "R1F": g.R1F, "Rc_single": g.Rc_single, "R1F_single": g.R1F_single,
                           "n_subjects": g.n_subjects, "n_sessions": g.n_sessions, "n_elements": g.n_elements}])
    out = Output({"coefficients": coefs, "variance components": g.components, "projection": g.projection},
                 [F.gtheory_figure(g)],
                 [f"R_c (within-person change) = {g.Rc:.3f}; R_1F (between-person differences) = {g.R1F:.3f}.",
                  g.note])
    if g.n_elements > 1:
        out.messages = [Message("warning", "note", POOLED_RELIABILITY_NOTE.format(k=g.n_elements,
                                                                                  rc1=g.Rc_single))]
    return out


POOLED_RELIABILITY_NOTE = (
    "R_c and R_1F over all {k} elements divide the residual by {k}, which assumes residuals independent across "
    "elements. Neighbouring channels and shared physiology correlate them, so the pooled values are optimistic. "
    "The one-element R_c ({rc1:.3f}) avoids the assumed noise reduction from averaging, but it can still be "
    "inflated, because correlated residuals and session artefacts shared by all elements (headband placement, "
    "global physiology) both enter the person x session component. That component cannot separate change in the "
    "measured state from such artefacts.")


def _change(study: Study, p: dict) -> Output:
    from ..longitudinal import change_detection
    t = change_detection(study, p["feature"], n_perm=int(p["n_perm"]), time=p["time"], rng=int(p["seed"]))
    series = study.wide(measures=[p["feature"]])[["subject", "order", p["feature"]]]
    counts = t["model"].value_counts()
    return Output({"change detection": t}, [F.change_figure(series, t, p["feature"])],
                  ["Models chosen: " + ", ".join(f"{m} {n}" for m, n in counts.items()) + "."])


def _growth(study: Study, p: dict) -> Output:
    from ..longitudinal import growth_curve
    gc = growth_curve(study, p["feature"], shape=p["shape"], time=p["time"])
    row = gc.table.iloc[0]
    tables = {"growth": gc.table, "per-subject slopes": gc.per_subject}
    if len(gc.arms):
        tables["by arm"] = gc.arms
    return Output(tables, [F.growth_figure(gc)],
                  [f"Population slope {row['slope']:+.4g} (SE {row['slope_se']:.3g}, p = {row['slope_p']:.3g}).",
                   gc.note])


def _coupling(study: Study, p: dict) -> Output:
    from ..coupling import coupling
    cov = ("order",) if p.get("adjust_order") else ()
    c = coupling(study, p["y"], p["x"], covariates=cov)
    row = c.table.iloc[0]
    out = Output({"coupling": c.table, "per-subject": c.per_subject},
                 [F.coupling_figure(study.wide(measures=[p["x"], p["y"]]), row["x"], row["y"], row)],
                 [f"Within-person b = {row['beta_within']:+.4g} (p = {row['p_within']:.3g}); between-person "
                  + (f"b = {row['beta_between']:+.4g} (p = {row['p_between']:.3g})."
                     if np.isfinite(row["beta_between"]) else "withheld (see the note).")])
    out.messages = [Message("warning", "note", n) for n in c.notes]
    return out


def _lagged(study: Study, p: dict) -> Output:
    from ..coupling import lagged_coupling
    t = lagged_coupling(study, p["x"], p["y"], max_lag=int(p["max_lag"]), time=p["time"])
    best = t.loc[t["r"].abs().idxmax()]
    return Output({"lagged coupling": t}, [F.lagged_figure(t, p["x"], p["y"])],
                  [f"Largest |r| at lag {int(best['lag'])}: r = {best['r']:+.3f} (q = {best['q']:.3g})."])


def _intervention(study: Study, p: dict) -> Output:
    from ..intervention import design_diagnostic, multilevel_phase_effect, phase_effects
    d = design_diagnostic(study)
    measures = list(p["measures"])
    eff = phase_effects(study, measures=measures, n_boot=int(p["n_boot"]), n_perm=int(p["n_perm"]),
                        rng=int(p["seed"]))
    tables = {"design diagnostic": d.per_subject, "phase effects": eff}
    ml = capture(multilevel_phase_effect, study, measures=measures)
    if ml.ok:
        tables["multilevel phase effect (time modelled)"] = ml.value
    summary = [d.message,
               f"Pooled r(phase, time) = {d.pooled_r:.2f}; switches staggered: {'yes' if d.staggered else 'no'}; "
               f"shared period effects estimable by design: {'no' if d.confounded else 'yes'}.",
               "Estimability by design is not absence of confounding: separating treatment from time still "
               "assumes that the period model fits the shared time course and that when a person starts treatment "
               "does not depend on how that person is changing."]
    return Output(tables, [F.intervention_figure(eff, d)], summary, ml.all_messages())


def _var(study: Study, p: dict) -> Output:
    from ..dynamics import daily_table, fit_var, granger_tests, make_panel
    variables = list(p["variables"])
    if len(variables) < 2:
        raise ValueError("A VAR needs at least two variables.")
    if p["source"] == "daily streams":
        data = daily_table(study, measures=variables, include_features=False)
        time = "day"
    else:
        data, time = study, "order"
    panel = make_panel(data, variables, time=time, standardise=bool(p["standardise"]),
                       detrend=bool(p["detrend"]), min_pairs=int(p["min_pairs"]))
    fits, coefs, tests, messages = [], [], [], []
    names = list(panel.variables)
    for person in panel.persons:
        out = capture(fit_var, person, p=int(p["lag"]))
        messages += [Message(m.level, m.category, f"subject {person.subject}: {m.text}", m.kind)
                     for m in out.all_messages()]
        if not out.ok:
            continue
        f = out.value
        fits.append({"subject": f.subject, "p": f.p, "n_obs": f.n_obs, "spectral_radius": f.spectral_radius})
        for lag in range(f.p):
            for i, target in enumerate(names):
                for j, src in enumerate(names):
                    coefs.append({"subject": f.subject, "lag": lag + 1, "target": target, "source": src,
                                  "coef": f.coefs[lag, i, j], "se": f.se[lag, i, j]})
        tests.append(granger_tests(f))
    if not fits:
        raise ValueError("No person had enough complete lagged observations for a VAR "
                         "(see the messages for each person).")
    C = pd.DataFrame(coefs)
    lag1 = C[C["lag"] == 1].groupby(["target", "source"])["coef"].mean().unstack().reindex(index=names, columns=names)
    out = Output({"fits": pd.DataFrame(fits), "coefficients": C, "Granger tests": pd.concat(tests, ignore_index=True)},
                 [F.var_figure(lag1.to_numpy(), names, len(fits))],
                 [f"Person-specific VAR({int(p['lag'])}) fitted for {len(fits)} of {len(panel.persons)} people "
                  f"on {', '.join(names)} ({time} grid)."])
    out.messages = messages
    return out


SPECS: dict[str, Spec] = {s.key: s for s in (
    Spec("reliability", "Reliability curve", "Reliability", "map", ("reliability_curve", "reliability_null"),
         "How similar a k-session average of a person's map is to the rest of their sessions, against k; "
         "with several people, against other people's sessions as a null.", _reliability),
    Spec("fingerprint", "Fingerprint", "Reliability", "map", ("fingerprint",),
         "Can each person be identified from one session among everybody's sessions?", _fingerprint),
    Spec("gtheory", "G-theory: R_c vs R_1F", "Reliability", "map", ("gtheory",),
         "Reliability of within-person change (R_c) separately from reliability of between-person "
         "differences (R_1F).", _gtheory),
    Spec("change", "Change detection", "Change", "feature", ("change_detection",),
         "Flat, drifting or shifted: the best of constant, linear trend and step per person, tested "
         "against session-to-session carry-over (an AR(1) null pooled over the study).", _change),
    Spec("growth", "Growth curve", "Change", "feature", ("growth_curve", "growth_random_slope"),
         "Population trajectory across people; a slope variance only with enough people.", _growth),
    Spec("coupling", "Within/between coupling", "Coupling", "pair",
         ("coupling", "coupling_between", "coupling_random_slope"),
         "Person-mean-centred multilevel model: the within-person and between-person effects, kept apart.",
         _coupling),
    Spec("lagged", "Lagged coupling", "Coupling", "pair", ("lagged_coupling",),
         "Within-person correlation of x at session t with y at t + k: which one leads?", _lagged),
    Spec("intervention", "Intervention phase effects", "Intervention", "features", (),
         "Per-person treatment - baseline effects with a permutation baseline, the phase-time confound "
         "diagnostic, and the multilevel effect with time modelled (only when switches are staggered).",
         _intervention),
    Spec("var", "Person-specific VAR", "Dynamics", "variables", (),
         "A vector autoregression inside each person: which variable predicts which at the next step.", _var),
)}


def run(study: Study, key: str, params: dict, *, id: int = 0, design: str = "") -> Result:
    """Run analysis ``key`` with ``params``; a refusal or failure is returned in ``error``, never raised."""
    spec = SPECS[key]
    res = Result(id=id, analysis=key, title=spec.title, params=dict(params), design=design)
    out = capture(spec.runner, study, params)
    res.messages = out.messages
    res.error = out.error
    if out.ok:
        o: Output = out.value
        res.tables = o.tables
        res.figures = [F.to_png(f) for f in o.figures]
        res.summary = [s for s in o.summary if s]
        res.messages = res.messages + o.messages
    return res


__all__ = ["Output", "Result", "SPECS", "Spec", "feature_choices", "gate", "map_choices", "map_key", "map_label",
           "pick", "run", "stream_choices"]
