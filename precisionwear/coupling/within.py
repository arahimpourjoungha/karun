"""Does a person's measure move when their own state departs from their own norm?

Regressing one feature on another across all sessions of all people mixes two
unrelated questions. *Between* people: do those who are more stressed in
general have a different heart rate from those who are less? *Within* a
person: when this person is more stressed than usual, does their heart rate
move? Only the second is a statement about the person, and the two can have
opposite signs in the same data (the ecological fallacy; a pooled slope then
recovers neither). Person-mean centring separates them,

    y(i,t) = b0 + bW (x(i,t) - xbar_i) + bB (xbar_i - xbar) + u_i [+ v_i (x(i,t) - xbar_i)] + e(i,t),

with bW the within-person coupling and bB the between-person effect. bB is
estimated from as many points as there are people and is withheld below the
``coupling_between`` threshold (8 people) rather than reported as a number
that invites over-reading. The random slope v_i lets coupling differ between
people; leaving it out when it exists makes the standard error of bW too
small, so it is included whenever the design has people enough to estimate
it (3+).

Two simpler within-person statistics complement the model: per-person rank
correlations with Benjamini-Hochberg control across people (no claim beyond
the people measured), and the repeated-measures correlation (one slope shared
by everybody, person intercepts free).

Serial correlation. The model takes a person's session residuals as
independent by default. ``residual="car1"`` (or ``"ar1"``) lets them carry
over from one session to the next (:mod:`precisionwear.longitudinal.mixed_ar`);
the table then reports the estimated ``rho`` and the likelihood-ratio p of
the correlated against the independent model.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from wnirs.analysis import RMCorr, fdr_bh, rmcorr

from ..core import Study
from ..design import DataShape, check, require
from ..conventions import TimeAxis
from ..longitudinal.data import time_axis
from ..longitudinal.mixed import fit_named
from ..longitudinal.mixed_ar import Residual
from ._pairs import centre, paired

TABLE_COLUMNS = ["y", "x", "beta_within", "se_within", "p_within", "q_within", "beta_between", "se_between",
                 "p_between", "slope_sd", "random_slope", "model", "n_subjects", "n_obs", "residual", "rho",
                 "p_lrt_residual"]


@dataclass
class Coupling:
    """Within- and between-person coupling for every (y, x) pair.

    ``table``: one row per pair (columns ``TABLE_COLUMNS``); ``q_within`` is
    BH across the pairs tested. ``per_subject``: y, x, subject, n, slope, r --
    descriptive, and with two or three people the honest headline.
    """
    table: pd.DataFrame
    per_subject: pd.DataFrame
    notes: list[str] = field(default_factory=list)


def coupling(study: Study, y: str | Sequence[str], x: str | Sequence[str], *, covariates: Sequence[str] = (),
             task: str | None = None, random_slope: bool | None = None, residual: Residual = "iid",
             time: TimeAxis = "order", override: bool = False) -> Coupling:
    """Person-mean-centred multilevel coupling of each ``y`` on each ``x``.

    Parameters
    ----------
    y, x : feature name or names
        Outcome(s) and predictor(s); every pair is fitted separately.
    covariates : sequence of str
        Extra fixed effects entered as they are: feature names, or ``"order"``
        (session order) to remove a shared drift that would otherwise
        masquerade as coupling.
    random_slope : bool, optional
        Random within-person slope by subject. Default: when 3+ people.
    residual : {'iid', 'ar1', 'car1'}
        Residual correlation between a person's sessions (module docstring).
        Serial correlation matters most when ``x`` itself changes slowly
        within a person; with ``x`` independent from session to session it
        changes the within-person standard error little.
    time : {'order', 'start'}
        Time axis of the serial correlation: sessions, or elapsed days.

    Returns
    -------
    Coupling
    """
    ys = [y] if isinstance(y, str) else list(y)
    xs = [x] if isinstance(x, str) else list(x)
    rows, per, notes = [], [], []
    for yy in ys:
        for xx in xs:
            P, _ = paired(study, xx, yy, "coupling", covariates=covariates, task=task, override=override)
            shape = DataShape.from_table(P)
            row, note = _fit_pair(study, P, shape, covariates, random_slope, override, residual, time)
            rows.append([P.attrs["y"], P.attrs["x"], *row])
            notes += [f"{P.attrs['y']} ~ {P.attrs['x']}: {n}" for n in note]
            per.append(_per_subject(P))
    table = pd.DataFrame(rows, columns=TABLE_COLUMNS)
    table["q_within"] = fdr_bh(table["p_within"].to_numpy())
    return Coupling(table, pd.concat(per, ignore_index=True), notes)


def _fit_pair(study, P, shape, covariates, random_slope, override, residual, time):
    notes = []
    n_subj = P["subject"].nunique()
    P = P.assign(**dict(zip(("x_within", "x_between"), centre(P, "x"))))
    if residual != "iid":
        P = P.assign(time_axis=time_axis(P, time))
    if random_slope is None:
        random_slope = bool(check(study, "coupling_random_slope", shape=shape))
    elif random_slope:
        require(study, "coupling_random_slope", shape=shape, override=override)
    fixed = ["x_within"] + (["x_between"] if n_subj >= 2 else []) + list(covariates)
    fit = fit_named(P, "y", fixed, group="subject", slope="x_within" if random_slope and n_subj >= 2 else None,
                    residual=residual, time="time_axis" if residual != "iid" else None)
    w = fit.coef("x_within")
    between = check(study, "coupling_between", shape=shape)
    if between and n_subj >= 2:
        b = fit.coef("x_between")
        bb = (b["estimate"], b["se"], b["p"])
    else:
        bb = (np.nan,) * 3
        notes.append(f"between-person effect withheld ({between.reason})")
    notes += fit.notes
    slope_sd = np.sqrt(fit.variance("subject", "x_within"))
    p_lrt = fit.lrt["p"] if fit.lrt else np.nan
    return [w["estimate"], w["se"], w["p"], np.nan, *bb, slope_sd, bool(random_slope and n_subj >= 2), fit.kind,
            n_subj, fit.n_obs, fit.residual, fit.rho, p_lrt], notes


def _per_subject(P: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sb, g in P.groupby("subject", sort=False):
        xv, yv = g["x"].to_numpy(float), g["y"].to_numpy(float)
        ok = np.ptp(xv) > 0 and np.ptp(yv) > 0
        rows.append([P.attrs["y"], P.attrs["x"], sb, len(g), np.polyfit(xv, yv, 1)[0] if ok else np.nan,
                     np.corrcoef(xv, yv)[0, 1] if ok else np.nan])
    return pd.DataFrame(rows, columns=["y", "x", "subject", "n", "slope", "r"])


def person_correlations(study: Study, x: str, y: str, *, method: Literal["spearman", "pearson"] = "spearman",
                        task: str | None = None, override: bool = False) -> pd.DataFrame:
    """Each person's own correlation of ``x`` with ``y``, BH-corrected across people.

    Under the null of no coupling in anybody, BH at 0.05 keeps the chance of
    calling any person coupled at about 5% however many people there are; the
    uncorrected per-person p values would call one in twenty.

    Returns
    -------
    DataFrame
        subject, n, r, p, q.
    """
    P, _ = paired(study, x, y, "person_correlation", task=task, override=override)
    fn = stats.spearmanr if method == "spearman" else stats.pearsonr
    rows = []
    for sb, g in P.groupby("subject", sort=False):
        if np.ptp(g["x"]) > 0 and np.ptp(g["y"]) > 0:
            res = fn(g["x"], g["y"])
            rows.append([sb, len(g), float(res[0]), float(res[1])])
        else:
            rows.append([sb, len(g), np.nan, np.nan])
    out = pd.DataFrame(rows, columns=["subject", "n", "r", "p"])
    out["q"] = fdr_bh(out["p"].to_numpy())
    out.attrs.update(x=P.attrs["x"], y=P.attrs["y"], method=method)
    return out


def rm_correlation(study: Study, x: str, y: str, *, task: str | None = None, override: bool = False) -> RMCorr:
    """Repeated-measures correlation of ``x`` and ``y`` (person intercepts, one shared slope).

    With one person it is the ordinary Pearson correlation of their series.
    """
    P, _ = paired(study, x, y, "rm_correlation", task=task, override=override)
    return rmcorr(P["x"].to_numpy(float), P["y"].to_numpy(float), P["subject"].to_numpy())
