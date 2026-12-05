"""Clinically interpretable effect sizes: Cohen's d / Hedges' g as AUC, SRD and NNT.

A standardised mean difference says how far apart two distributions are in
SD units, which is hard to act on. Kraemer & Kupfer (2006, Biol Psychiatry
59:990-996) recommend three equivalent translations that answer a clinical
question directly:

AUC   probability that a randomly chosen treated observation is better than
      a randomly chosen control observation (ties count one half). For two
      normal distributions with equal variance, ``AUC = Phi(d / sqrt(2))``;
      without any distributional assumption it is the Mann-Whitney
      statistic ``U / (n_t n_c)`` (McGraw & Wong 1992's "common language
      effect size").
SRD   success-rate difference, ``2 AUC - 1``: how much more often the treated
      observation wins a random pairing than loses it. 0 = no effect,
      1 = every treated observation beats every control one.
NNT   number needed to treat, ``1 / SRD``: how many treated-control pairings
      it takes, on average, to see one more "win" for treatment than for
      control.

Everything here is signed "treated minus control": AUC > 0.5, SRD > 0 and
NNT > 0 mean the treated values are *higher*. Whether higher is better
depends on the measure (higher stress is worse); flip the sign for measures
where lower is better. A negative NNT is a number needed to harm, and at
SRD = 0 the NNT is infinite, so an NNT confidence interval that crosses
"no effect" is two disjoint pieces (Altman 1998, BMJ 317:1309); report the
SRD interval in that case, which is why only the SRD and AUC carry intervals.

Within one person (``phase_effects``) the "observations" are that person's
sessions: AUC is the probability that a random treatment session exceeds a
random baseline session of the same person. It is a statement about the
person's session-to-session distribution, not about a population of
patients, and the NNT reads as "treatment-baseline session pairings per one
extra pairing favouring treatment".
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

SQRT2 = np.sqrt(2.0)


def d_to_auc(d):
    """AUC = Phi(d / sqrt 2) for two equal-variance normal distributions (Kraemer & Kupfer 2006)."""
    return stats.norm.cdf(np.asarray(d, float) / SQRT2)


def auc_to_d(auc):
    """Inverse of :func:`d_to_auc`: ``d = sqrt 2 * Phi^-1(AUC)``."""
    return SQRT2 * stats.norm.ppf(np.asarray(auc, float))


def auc_to_srd(auc):
    """Success-rate difference ``2 AUC - 1``."""
    return 2.0 * np.asarray(auc, float) - 1.0


def srd_to_nnt(srd):
    """Number needed to treat ``1 / SRD`` (signed; infinite at SRD = 0)."""
    srd = np.asarray(srd, float)
    with np.errstate(divide="ignore"):
        return np.where(srd == 0, np.inf, 1.0 / np.where(srd == 0, 1.0, srd))


def d_to_nnt(d):
    """NNT implied by a standardised mean difference under the normal model."""
    return srd_to_nnt(auc_to_srd(d_to_auc(d)))


def auc_mann_whitney(treated, control) -> float:
    """Nonparametric AUC: P(treated > control) + 0.5 P(tie), over every treated-control pair.

    Equals ``U / (n_t n_c)`` of the Mann-Whitney test. Assumes nothing about
    the shape of either distribution, only that observations within each
    group are exchangeable. NaN when either group is empty.
    """
    t = np.asarray(treated, float)
    c = np.asarray(control, float)
    t, c = t[np.isfinite(t)], c[np.isfinite(c)]
    if not t.size or not c.size:
        return np.nan
    return float(_auc_rows(t[None], c[None])[0])


def _auc_rows(T: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Mann-Whitney AUC of every row pair (T: r x n_t, C: r x n_c)."""
    diff = T[:, :, None] - C[:, None, :]
    return ((diff > 0).sum(axis=(1, 2)) + 0.5 * (diff == 0).sum(axis=(1, 2))) / (T.shape[1] * C.shape[1])


def _hedges(T: np.ndarray, C: np.ndarray) -> np.ndarray:
    nt, nc = T.shape[1], C.shape[1]
    sp = np.sqrt(((nt - 1) * T.var(axis=1, ddof=1) + (nc - 1) * C.var(axis=1, ddof=1)) / (nt + nc - 2))
    j = 1 - 3 / (4 * (nt + nc) - 9)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(sp > 0, j * (T.mean(axis=1) - C.mean(axis=1)) / sp, np.nan)


def effect_translation(treated, control, *, n_boot: int = 2000, ci: float = 0.95,
                       rng: np.random.Generator | int | None = None) -> dict:
    """Hedges' g and its AUC / SRD / NNT, normal-theory and nonparametric, with bootstrap CIs.

    Resamples each group with replacement (percentile intervals). The
    normal-theory AUC (``auc_normal = Phi(g / sqrt 2)``) is efficient when
    both groups are normal with equal variance; the Mann-Whitney AUC
    (``auc_mw``) stays valid when they are not (skew, ceiling effects,
    unequal spread), so a large gap between the two is itself a sign that
    the normal translation should not be read literally.

    Returns
    -------
    dict
        n_treated, n_control, g, g_low, g_high, auc_normal, auc_normal_low,
        auc_normal_high, auc_mw, auc_mw_low, auc_mw_high, srd (from auc_mw),
        srd_low, srd_high, nnt (from auc_mw), nnt_normal (from g).
    """
    rng = np.random.default_rng(rng)
    t = np.asarray(treated, float)
    c = np.asarray(control, float)
    t, c = t[np.isfinite(t)], c[np.isfinite(c)]
    if t.size < 2 or c.size < 2:
        raise ValueError("Each group needs at least two finite values.")
    g = float(_hedges(t[None], c[None])[0])
    auc = float(_auc_rows(t[None], c[None])[0])
    Tb = t[rng.integers(t.size, size=(n_boot, t.size))]
    Cb = c[rng.integers(c.size, size=(n_boot, c.size))]
    gb = _hedges(Tb, Cb)
    ab = _auc_rows(Tb, Cb)
    q = [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100]
    g_lo, g_hi = np.nanpercentile(gb, q)
    a_lo, a_hi = np.percentile(ab, q)
    return dict(n_treated=t.size, n_control=c.size, g=g, g_low=g_lo, g_high=g_hi,
                auc_normal=float(d_to_auc(g)), auc_normal_low=float(d_to_auc(g_lo)),
                auc_normal_high=float(d_to_auc(g_hi)), auc_mw=auc, auc_mw_low=a_lo, auc_mw_high=a_hi,
                srd=float(auc_to_srd(auc)), srd_low=float(auc_to_srd(a_lo)), srd_high=float(auc_to_srd(a_hi)),
                nnt=float(srd_to_nnt(auc_to_srd(auc))), nnt_normal=float(d_to_nnt(g)))


@dataclass(frozen=True)
class EffectInterpretation:
    """A standardised mean difference in the three clinical metrics (see module docstring)."""
    d: float
    auc: float
    srd: float
    nnt: float

    def __str__(self) -> str:
        if not np.isfinite(self.d):
            return "No finite effect size."
        if self.srd == 0:
            return (f"d = {self.d:.2f}: treated and control values are equally likely to be the higher one "
                    f"(AUC = 0.50); no number needed to treat.")
        side = "treated" if self.d > 0 else "control"
        nnt = abs(self.nnt)
        kind = "treat (NNT)" if self.d > 0 else "harm (NNH, treated values lower)"
        return (f"d = {self.d:.2f}: a random {side} observation is the higher one with probability "
                f"{max(self.auc, 1 - self.auc):.2f} (AUC = {self.auc:.2f}, SRD = {self.srd:+.2f}); number needed "
                f"to {kind} = {nnt:.1f}. Assumes two equal-variance normal distributions.")


def interpret_effect(g: float) -> EffectInterpretation:
    """Translate Cohen's d or Hedges' g into AUC, SRD and NNT (Kraemer & Kupfer 2006).

    ``str()`` of the result is a one-sentence reading. No "small / medium /
    large" label is attached: Kraemer & Kupfer's point is that the clinical
    importance of, say, NNT = 8 depends on the cost and risk of the
    treatment and on what is being prevented, which a threshold cannot know.
    """
    g = float(g)
    auc = float(d_to_auc(g))
    srd = float(auc_to_srd(auc))
    return EffectInterpretation(g, auc, srd, float(srd_to_nnt(srd)))
