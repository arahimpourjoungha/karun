"""State, trait and measurement error of a multi-item scale measured on many occasions.

:func:`~karun.longitudinal.state_trait` splits a feature's variance into
between-person (trait) and within-person (state) parts. Within-person
variance also contains measurement error, so a noisy item looks more
state-like than the construct it measures: momentary inattention ratings that
fluctuate because the item is unreliable, not because attention does. Latent
state-trait theory separates the two when several items measure the same
occasion (Steyer et al. 1999; applied to ADHD by Litson et al. 2018, Burns
et al. 2020). In a dense-sampling design the same separation comes from the
persons x occasions x items variance decomposition of
:func:`~karun.longitudinal.gtheory`,

    y(i,t,k) = mu + c_k + p_i + (pc)_ik + (ps)_it + e(i,t,k),

read as

* trait: ``p`` -- the person's stable level on the scale;
* item-specific trait: ``pc`` -- stable person-by-item differences (method
  or item specificity in LST terms);
* state: ``ps`` -- occasion-specific deviation shared by the items, i.e. the
  person genuinely scoring higher or lower today;
* error: ``e`` -- item-by-occasion noise.

For a score averaged over m items the item-specific and error parts shrink by
1/m. The table reports, for one item and for the m-item mean, the shares of
total variance and the LST coefficients relative to the reliable part:
consistency = trait / (trait + item trait/m + state) and occasion
specificity = state / (the same), together with the within-person share a
one-level split would report, which counts error as state.

Assumptions: the items measure one construct on the same scale and
direction (reverse-code first, e.g. with :func:`karun.io.composite`'s item
catalogue); item errors are independent. Errors shared by all items on an
occasion (a bad day for answering questionnaires, a response style) are
indistinguishable from state and stay in ``ps``.

State carry-over. Trait-state-occasion models (Cole et al. 2005) add an
autoregression of the state: does a high-symptom day spill into the next?
Measurement error does not carry over from one occasion to the next, so the
lag-1 autocovariance of a person's item means is the state's alone, and
dividing it by the state variance gives a carry-over corrected for error;
the plain autocorrelation of the scale score is attenuated towards zero by
the error in its denominator. Centring on each person's own mean biases both the lag-1 autocovariance
and the variance downwards, and a slowly moving state loses part of its
variance to the person's mean (so ``state`` above, a variance around each
person's mean, understates a persistent state's stationary variance).
``carry_over`` therefore fits an AR(1) state plus white error to the
centred item means by two moments -- the centred variance and lag-1
autocovariance, whose expectations are computed exactly for each person's
series length -- with the error variance taken from the item decomposition,
which carry-over does not affect; ``state_variance_stationary`` is the state
variance this implies. It uses consecutive
sessions only (``order`` one apart), assumes a stationary AR(1) state shared
by everybody, and reports ``carry_over_naive`` (the plain lag-1
autocorrelation of the centred item means) alongside.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from ..core import Study
from ..design import DataShape, require
from .data import long_table
from .gtheory import gtheory

TABLE = ["items", "trait_pct", "item_trait_pct", "state_pct", "error_pct", "reliability", "consistency",
         "occasion_specificity", "naive_within_pct"]


@dataclass
class StateTraitError:
    """``components``: variance of trait, item_trait, state, error (and item means, not part of person scores).

    ``table``: one row for a single item and one for the mean of all items
    (columns ``TABLE``; percentages of the score's total variance,
    coefficients as fractions). ``carry_over``: error-corrected lag-1
    autoregression of the state; ``carry_over_naive``: the plain lag-1
    autocorrelation of the centred item means (module docstring).
    """
    components: pd.DataFrame
    table: pd.DataFrame
    n_subjects: int
    n_sessions: int
    n_items: int
    note: str
    carry_over: float = np.nan
    carry_over_naive: float = np.nan
    n_lag_pairs: int = 0
    state_variance_stationary: float = np.nan


def state_trait_error(study: Study, items: Sequence[str], *, task: str | None = None,
                      override: bool = False) -> StateTraitError:
    """Separate trait, state and measurement error in a scale of at least two items.

    Parameters
    ----------
    items : sequence of feature names
        Items of one scale, coded in the same direction, each with one value
        per session (for EMA, e.g. the session-aligned or daily mean of each
        item).
    """
    items = list(items)
    if len(items) < 2:
        raise ValueError("State and error are only separable with at least two items per occasion.")
    T = long_table(study, items, task=task)
    require(study, "state_trait_error", shape=DataShape.from_table(T), override=override)
    g = gtheory(study, items, task=task, override=override)
    v = g.components.set_index("component")["variance"]
    trait, item_trait, state, error = (float(v[c]) for c in ("person", "personChannel", "personSession",
                                                             "residual"))
    comps = pd.DataFrame({"component": ["trait", "item_trait", "state", "error", "item_means"],
                          "variance": [trait, item_trait, state, error, float(v["channel"])]})
    rows = []
    for m in (1, g.n_elements):
        parts = np.array([trait, item_trait / m, state, error / m])
        total, true = parts.sum(), parts[:3].sum()
        pct = 100 * parts / total
        rows.append([m, *pct, true / total, trait / true if true > 0 else np.nan,
                     state / true if true > 0 else np.nan, 100 * (state + error / m) / total])
    table = pd.DataFrame(rows, columns=TABLE)
    note = g.note
    if state <= 1e-12:
        note += " No occasion-specific variance beyond item error was found: the within-person spread is noise."
    phi, naive, s2, n_pairs = _carry_over(T, error, g.n_elements)
    if n_pairs and not np.isfinite(phi):
        note += " State carry-over not estimable (no state variance beyond error, or beyond (-1, 1))."
    return StateTraitError(comps, table, g.n_subjects, g.n_sessions, g.n_elements, note, phi, naive, n_pairs, s2)


def _carry_over(T: pd.DataFrame, error: float, m: int) -> tuple[float, float, float, int]:
    """Error-corrected lag-1 autoregression of the state (module docstring): (phi, naive, state variance, pairs)."""
    wide = T.pivot_table(index=["subject", "order"], columns="element", values="value", aggfunc="mean")
    comp = wide.dropna().mean(axis=1).rename("y").reset_index()           # occasions with every item
    comp = comp[np.isfinite(comp["order"].to_numpy(float))].sort_values(["subject", "order"])
    comp["d"] = comp["y"] - comp.groupby("subject")["y"].transform("mean")
    nxt = comp.groupby("subject")[["order", "d"]].shift(-1)
    ok = (nxt["order"] - comp["order"]).eq(1)
    n_pairs = int(ok.sum())
    if n_pairs < 10:
        return np.nan, np.nan, np.nan, n_pairs
    acov = float((comp["d"][ok] * nxt["d"][ok]).mean())
    var_d = float(np.mean(comp["d"] ** 2))
    naive = acov / var_d
    e_m = error / m
    lengths = comp.groupby("subject").size()
    occ_n, occ_w = np.unique(comp["subject"].map(lengths).to_numpy(int), return_counts=True)
    pair_n, pair_w = np.unique(comp.loc[ok, "subject"].map(lengths).to_numpy(int), return_counts=True)

    def moments(phi: float, n: int) -> tuple[float, float, float, float]:
        k = np.arange(n)
        R = phi ** np.abs(k[:, None] - k[None, :])
        C = np.eye(n) - 1.0 / n
        CLC = C @ np.eye(n, k=1) @ C
        # centred lag-1 product and centred square, for a unit AR(1) state and for unit white error
        return (np.trace(CLC @ R) / (n - 1), np.trace(C @ R @ C) / n, np.trace(CLC) / (n - 1), np.trace(C) / n)

    def parts(phi: float) -> tuple[float, float]:
        a = np.dot(pair_w, [moments(phi, int(n))[0] for n in pair_n]) / pair_w.sum()
        a0 = np.dot(pair_w, [moments(phi, int(n))[2] for n in pair_n]) / pair_w.sum()
        v = np.dot(occ_w, [moments(phi, int(n))[1] for n in occ_n]) / occ_w.sum()
        v0 = np.dot(occ_w, [moments(phi, int(n))[3] for n in occ_n]) / occ_w.sum()
        s2 = (var_d - e_m * v0) / v                         # stationary state variance implied by phi
        return s2, s2 * a + e_m * a0 - acov

    if parts(0.0)[0] <= 0:                                 # no within-person variance beyond error
        return np.nan, naive, np.nan, n_pairs
    lo, hi = -0.99, 0.99
    if parts(lo)[1] > 0 or parts(hi)[1] < 0:
        return np.nan, naive, np.nan, n_pairs
    phi = float(brentq(lambda f: parts(f)[1], lo, hi))
    return phi, naive, float(parts(phi)[0]), n_pairs
