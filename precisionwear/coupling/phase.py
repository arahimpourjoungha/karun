"""Does coupling depend on phase (on versus off medication, baseline versus treatment)?

Two complementary tests of the same question:

* **Fisher z.** The within-person (repeated-measures) correlation is computed
  separately in each phase, centring each person within each phase so that
  a phase shift in either feature's level cannot pose as coupling. The two
  correlations come from disjoint sessions and are compared as independent,

      z = (atanh r_a - atanh r_b) / sqrt(1/(df_a - 1) + 1/(df_b - 1)),

  with df the repeated-measures degrees of freedom (n - people - 1), which
  reduces to the textbook 1/(n - 3) for one person.
* **Interaction in a multilevel model.** y on the within-phase-centred x,
  the phase, and their product, with a person random intercept (and a random
  slope when there are people enough). The product term is the change in
  coupling slope from phase a to phase b, in the units of y per unit of x,
  which is what a correlation comparison cannot give.

A correlation can differ between phases because the spread of x differs
while the slope is identical, and vice versa; when the two tests disagree,
that is usually why.

The multilevel model takes ``residual="ar1"``/``"car1"`` for serially
correlated session residuals (:mod:`precisionwear.longitudinal.mixed_ar`).
This matters more here than for plain coupling: the phase indicator is a
slowly varying predictor (one switch), whose standard error independent
residuals understate when residuals carry over. The Fisher z test assumes
independent sessions either way.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats
from wnirs.analysis import rmcorr

from ..core import Study
from ..design import DataShape, check, require
from ..conventions import TimeAxis
from ..longitudinal.data import time_axis
from ..longitudinal.mixed import fit_named
from ..longitudinal.mixed_ar import Residual
from ._pairs import centre, paired


@dataclass
class PhaseModeration:
    """Coupling in each of two phases and the tests of their difference.

    ``correlations``: phase, r, df, n, n_subjects. ``z``/``p_fisher``: the
    Fisher comparison (phase a minus phase b). ``interaction``: estimate, se,
    p of the slope change from a to b; ``slopes``: the within-person slope in
    each phase from the same model. ``residual``, ``rho`` and ``lrt``:
    the model's residual structure, its autocorrelation and the
    likelihood-ratio test against independent residuals (None for 'iid').
    """
    phases: tuple[str, str]
    correlations: pd.DataFrame
    z: float
    p_fisher: float
    interaction: pd.Series
    slopes: dict[str, float]
    notes: list[str] = field(default_factory=list)
    residual: str = "iid"
    rho: float = 0.0
    lrt: dict | None = None


def phase_moderation(study: Study, x: str, y: str, *, phases: Sequence[str] | None = None,
                     task: str | None = None, random_slope: bool | None = None, residual: Residual = "iid",
                     time: TimeAxis = "order", override: bool = False) -> PhaseModeration:
    """Test whether the within-person coupling of ``y`` on ``x`` differs between two phases.

    Parameters
    ----------
    phases : pair of str, optional
        The two phases to compare, as (a, b). Default: the two phases present
        (in sorted order); more than two must be chosen explicitly.
    random_slope : bool, optional
        Random within-person slope by subject; default when 3+ people.
    residual : {'iid', 'ar1', 'car1'}
        Residual correlation between a person's sessions in the model.
    time : {'order', 'start'}
        Time axis of that correlation.
    """
    P, _ = paired(study, x, y, "phase_moderation", task=task, override=override)
    P = P[P["phase"].notna()].assign(phase=lambda d: d["phase"].astype(str))
    present = sorted(P["phase"].unique())
    if phases is None:
        if len(present) != 2:
            raise ValueError(f"Choose two phases to compare; present: {present}.")
        phases = present
    a, b = map(str, phases)
    missing = {a, b} - set(present)
    if missing:
        raise ValueError(f"Phase(s) {sorted(missing)} not found; present: {present}.")
    P = P[P["phase"].isin([a, b])].reset_index(drop=True)
    P = P.assign(x_within=centre(P, "x", ("subject", "phase"))[0],
                 **{f"phase[{b}]": (P["phase"] == b).astype(float)})
    P[f"x_within:phase[{b}]"] = P["x_within"] * P[f"phase[{b}]"]

    corr = []
    for ph in (a, b):
        q = P[P["phase"] == ph]
        rc = rmcorr(q["x"].to_numpy(float), q["y"].to_numpy(float), q["subject"].to_numpy())
        corr.append([ph, rc.r, rc.df, rc.n, rc.n_subjects])
    C = pd.DataFrame(corr, columns=["phase", "r", "df", "n", "n_subjects"])
    if (C["df"] < 2).any():
        raise ValueError(f"Too few sessions in a phase for a correlation: {C[['phase', 'n']].to_dict('records')}.")
    zr = np.arctanh(np.clip(C["r"].to_numpy(float), -1 + 1e-12, 1 - 1e-12))
    z = float((zr[0] - zr[1]) / np.sqrt(np.sum(1 / (C["df"].to_numpy(float) - 1))))

    shape = DataShape.from_table(P)
    if random_slope is None:
        random_slope = bool(check(study, "coupling_random_slope", shape=shape))
    elif random_slope:
        require(study, "coupling_random_slope", shape=shape, override=override)
    n_subj = P["subject"].nunique()
    inter = f"x_within:phase[{b}]"
    if residual != "iid":
        P = P.assign(time_axis=time_axis(P, time))
    fit = fit_named(P, "y", [f"phase[{b}]", "x_within", inter], group="subject",
                    slope="x_within" if random_slope and n_subj >= 2 else None, residual=residual,
                    time="time_axis" if residual != "iid" else None)
    i = fit.coef(inter)[["estimate", "se", "p"]]
    slope_a = float(fit.coef("x_within")["estimate"])
    return PhaseModeration((a, b), C, z, float(2 * stats.norm.sf(abs(z))), i,
                           {a: slope_a, b: slope_a + float(i["estimate"])}, fit.notes, fit.residual, fit.rho,
                           fit.lrt)
