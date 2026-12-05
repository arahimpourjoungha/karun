"""Per-person phase effects: treatment minus baseline, with a chance baseline.

In a single-case intervention study every comparison is within one person:
that person's treatment sessions against their own baseline sessions. The
natural effect size is Hedges' g on the within-person session-to-session SD.
Two things make a raw g hard to read and are handled here.

Small-sample inflation. ``|g|`` is biased away from zero at the session counts
these studies have: with 3 treatment and 7 baseline sessions, pure noise gives
a median ``|g|`` near 0.5. Shuffling the arm labels over the person's sessions
gives the ``|g|`` expected by chance at exactly that sample size, so effects
from measures with different session counts are compared on the *excess*
``|g| - null |g|``.

Time. The permutation null treats sessions as exchangeable. When every
treatment session follows every baseline session, slow drift (practice,
habituation, season, device ageing) breaks exchangeability in exactly the way
a treatment effect would, and the test cannot tell them apart. The function
therefore runs :func:`~precisionwear.intervention.design_diagnostic` and warns;
:mod:`precisionwear.intervention.confound` holds the analyses that separate
the two where the design allows it.
"""
from __future__ import annotations

import warnings
from typing import Sequence

import numpy as np
import pandas as pd

from wnirs.analysis import fdr_bh

from ..core import Study
from ._common import FEATURE, Labels, TimeAxis, TimeConfoundWarning, feature_table
from .clinical import _auc_rows, auc_to_srd, d_to_auc, srd_to_nnt
from .confound import design_diagnostic


def hedges_g(treated, baseline) -> float:
    """Small-sample corrected standardised mean difference, treated minus baseline.

    The denominator is the pooled within-arm SD, so g is in units of the
    person's ordinary session-to-session variation. NaN when either arm has
    fewer than two values or the pooled SD is zero.
    """
    t, b = np.asarray(treated, float), np.asarray(baseline, float)
    x = np.concatenate([t, b])[None]
    m = np.concatenate([np.ones(t.size, bool), np.zeros(b.size, bool)])[None]
    return float(_g_rows(x, m)[0])


def _g_rows(X: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Hedges' g of every row of ``X`` with treatment mask ``M`` (same shape)."""
    n = X.shape[1]
    nt = M.sum(axis=1)
    nb = n - nt
    with np.errstate(invalid="ignore", divide="ignore"):
        mt = np.where(M, X, 0).sum(axis=1) / nt
        mb = np.where(M, 0, X).sum(axis=1) / nb
        ss = np.where(M, X - mt[:, None], X - mb[:, None]) ** 2
        sp = np.sqrt(ss.sum(axis=1) / (n - 2))
        j = 1 - 3 / (4 * n - 9)
        g = j * (mt - mb) / sp
    return np.where((nt >= 2) & (nb >= 2) & (sp > 0), g, np.nan)


def _one_series(t: np.ndarray, b: np.ndarray, n_boot: int, n_perm: int, ci: float,
                rng: np.random.Generator) -> dict:
    x = np.concatenate([t, b])
    mask = np.concatenate([np.ones(t.size, bool), np.zeros(b.size, bool)])
    g = _g_rows(x[None], mask[None])[0]

    boot = np.concatenate([t[rng.integers(t.size, size=(n_boot, t.size))],
                           b[rng.integers(b.size, size=(n_boot, b.size))]], axis=1)
    gb = _g_rows(boot, np.broadcast_to(mask, boot.shape))
    gb = gb[np.isfinite(gb)]
    tail = (1 - ci) / 2 * 100
    lo, hi = np.percentile(gb, [tail, 100 - tail]) if gb.size >= 50 else (np.nan, np.nan)

    perm = rng.permuted(np.broadcast_to(mask, (n_perm, mask.size)), axis=1)
    null = np.abs(_g_rows(np.broadcast_to(x, perm.shape), perm))
    null = null[np.isfinite(null)]
    if null.size and np.isfinite(g):
        null_abs = float(np.median(null))
        p = (1 + np.sum(null >= abs(g) - 1e-12)) / (null.size + 1)
    else:
        null_abs = p = np.nan
    auc = float(d_to_auc(g))
    srd = float(auc_to_srd(auc))
    return dict(n_baseline=b.size, n_treatment=t.size, mean_baseline=b.mean(), mean_treatment=t.mean(),
                difference=t.mean() - b.mean(), g=g, g_low=lo, g_high=hi, abs_g=abs(g),
                null_abs_g=null_abs, excess_abs_g=abs(g) - null_abs, p_perm=p,
                auc=auc, auc_low=float(d_to_auc(lo)), auc_high=float(d_to_auc(hi)), srd=srd,
                nnt=float(srd_to_nnt(srd)), auc_mw=float(_auc_rows(t[None], b[None])[0]))


def phase_effects(study: Study, *, baseline: Labels = "baseline", treatment: Labels = "treatment",
                  modalities: Sequence[str] | None = None, measures: Sequence[str] | None = None,
                  tasks: Sequence[str] | None = None, min_sessions: int = 3, n_boot: int = 2000,
                  n_perm: int = 1000, ci: float = 0.95, time: TimeAxis = "order",
                  rng: np.random.Generator | int | None = None) -> pd.DataFrame:
    """Treatment minus baseline per person and feature, with bootstrap CI and permutation baseline.

    For every subject x feature with at least ``min_sessions`` sessions in
    each arm:

    difference      mean(treatment) - mean(baseline), in the feature's units
    g, g_low/high   Hedges' g and a percentile bootstrap CI, resampling
                    sessions within each arm
    null_abs_g      median ``|g|`` over random relabellings of that person's
                    sessions: the ``|g|`` expected with no effect at this
                    sample size
    excess_abs_g    ``|g| - null_abs_g``; the quantity to compare across
                    measures, domains and people with different session counts
    p_perm          two-sided label-permutation p of ``|g|``
    q_perm          BH-FDR across features within each subject (correcting
                    across subjects would let one person's effects lower
                    another person's threshold)
    auc, auc_low/high  Phi(g / sqrt 2): probability that a random treatment
                    session exceeds a random baseline session, under
                    normality, with the g interval carried through
                    (Kraemer & Kupfer 2006; :mod:`.clinical`)
    srd, nnt        success-rate difference ``2 auc - 1`` and its reciprocal,
                    signed treated minus baseline (negative: lower under
                    treatment; flip for measures where lower is better)
    auc_mw          the same probability without the normal assumption
                    (Mann-Whitney U / n_t n_b over this person's sessions)

    What it can conclude: whether this person's treatment sessions differ
    from their baseline sessions by more than random relabelling of the same
    sessions produces. What it cannot: that the treatment caused the
    difference. The permutation null assumes exchangeable sessions; with the
    phases in two consecutive blocks, any drift over the study makes the
    later block differ and shows up here as a "significant" phase effect. The
    design diagnostic is computed and a :class:`TimeConfoundWarning` is
    issued when that is the case; ``r_phase_time`` is attached to every row.

    Parameters
    ----------
    study : Study
        Phase labels come from ``sessions.phase``.
    baseline, treatment : str or sequence of str
        Phase labels belonging to each arm; sessions in other phases are ignored.
    min_sessions : int
        Per arm; at least 2, since g needs a within-arm SD.
    n_boot, n_perm : int
    ci : float
        Coverage of the bootstrap interval.
    rng : Generator, int or None

    Returns
    -------
    pandas.DataFrame
        One row per subject x feature (modality, task, measure).
    """
    if min_sessions < 2:
        raise ValueError("min_sessions must be at least 2: Hedges' g needs a within-arm SD.")
    rng = np.random.default_rng(rng)
    F = feature_table(study, baseline, treatment, modalities=modalities, measures=measures, tasks=tasks,
                      time=time)
    diag = design_diagnostic(study, baseline=baseline, treatment=treatment, time=time, warn=False)
    if diag.confounded:
        warnings.warn(diag.message, TimeConfoundWarning, stacklevel=2)
    rows = []
    for key, q in F.groupby(["subject", *FEATURE], sort=True):
        t = q.loc[q["treated"], "value"].to_numpy(float)
        b = q.loc[~q["treated"], "value"].to_numpy(float)
        if t.size < min_sessions or b.size < min_sessions:
            continue
        rows.append(dict(zip(["subject", *FEATURE], key)) | _one_series(t, b, n_boot, n_perm, ci, rng))
    if not rows:
        raise ValueError(f"No subject x feature has {min_sessions}+ sessions in both arms.")
    out = pd.DataFrame(rows)
    out["q_perm"] = out.groupby("subject")["p_perm"].transform(lambda p: fdr_bh(p.to_numpy()))
    r = diag.per_subject.set_index("subject")["r_phase_time"]
    out["r_phase_time"] = out["subject"].map(r)
    return out
