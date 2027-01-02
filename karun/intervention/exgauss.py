"""Ex-Gaussian reaction-time parameters per session, as Study features.

Mean RT mixes two things: how fast a person usually responds and how often
they drift off. The ex-Gaussian distribution, the sum of a normal (mean
``mu``, SD ``sigma``) and an exponential (mean ``tau``), separates them: ``mu``
and ``sigma`` describe the bulk of responses, ``tau`` the slow tail. An
elevated ``tau`` -- occasional very slow responses -- is among the most
replicated behavioural findings in ADHD (Kofler et al. 2013, Clin Psychol Rev
33:795; Leth-Steensen et al. 2000, Acta Psychol 104:167), commonly read as
attentional lapses; a treatment can therefore change ``tau`` without moving
``mu``.

Unlike the diffusion model (:mod:`~karun.intervention.ddm`), the ex-Gaussian
is a description of the RT distribution, not a process model, and needs no
accuracy: it applies to go/no-go, n-back and any task with responses, and is
unaffected by ceiling accuracy. Its parameters are *not* cognitive processes
(tau is not a pure "lapse" parameter; Matzke & Wagenmakers 2009, Psychon Bull
Rev 16:798), and it needs more trials than a mean: with fewer than about 50
correct responses per session ``tau`` and ``sigma`` trade off and are noisy.

Fitting is by maximum likelihood (``scipy.stats.exponnorm``), started from
the method of moments, on correct responses within ``rt_range`` by default.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from scipy import optimize, stats

EXG_MEASURES = ("exg_mu", "exg_sigma", "exg_tau", "exg_n_trials")


def fit_exgauss(rt: np.ndarray) -> tuple[float, float, float]:
    """Maximum-likelihood (mu, sigma, tau) of one RT sample (NaN for fewer than 10 values)."""
    x = np.asarray(rt, float)
    x = x[np.isfinite(x)]
    if x.size < 10:
        return (np.nan,) * 3
    m, sd = x.mean(), x.std(ddof=1)
    skew = float(stats.skew(x))
    tau0 = sd * (max(skew, 0.05) / 2) ** (1 / 3)                    # method of moments (Lacouture & Cousineau 2008)
    sig0 = np.sqrt(max(sd ** 2 - tau0 ** 2, (0.1 * sd) ** 2))
    start = np.array([m - tau0, np.log(sig0), np.log(tau0)])

    def nll(p):
        mu, ls, lt = p
        s, t = np.exp(ls), np.exp(lt)
        return -float(np.sum(stats.exponnorm.logpdf(x, t / s, loc=mu, scale=s)))

    res = optimize.minimize(nll, start, method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-8, maxiter=4000))
    mu, ls, lt = res.x
    return float(mu), float(np.exp(ls)), float(np.exp(lt))


def exgauss_features(trials: pd.DataFrame, *, rt: str = "rt", correct: str | None = "correct",
                     rt_scale: float = 1.0, tasks: Sequence[str] | None = None, min_trials: int = 30,
                     rt_range: tuple[float, float] = (0.15, 5.0), modality: str = "behaviour") -> pd.DataFrame:
    """Trial tables -> one ex-Gaussian fit per subject x session x task, as long features.

    Add the result with ``study.add_features(exgauss_features(trials))``.

    Parameters
    ----------
    trials : DataFrame
        One row per response with subject, session, task (optional; ``"all"``),
        an RT column and, unless ``correct=None``, a correct column.
    correct : str or None
        Fit correct responses only (default); None fits every response.
    rt_scale : float
        Multiplies RTs into seconds (0.001 for milliseconds); parameters are in seconds.
    min_trials : int
        Sessions with fewer usable responses get NaN parameters (``exg_n_trials`` still reported).
    rt_range : (float, float)
        Responses outside it (seconds) are anticipations or non-responses and are dropped.
    """
    need = {"subject", "session", rt} | ({correct} if correct else set())
    if missing := need - set(trials.columns):
        raise ValueError(f"trial table is missing {sorted(missing)}.")
    T = trials.assign(task=trials["task"] if "task" in trials else "all")
    if tasks is not None:
        T = T[T["task"].isin(tasks)]
    rows = []
    for (sb, ses, tk), q in T.groupby(["subject", "session", "task"], sort=True):
        r = q[rt].to_numpy(float) * rt_scale
        keep = np.isfinite(r) & (r >= rt_range[0]) & (r <= rt_range[1])
        if correct:
            keep &= q[correct].to_numpy(bool)
        n = int(keep.sum())
        mu, sigma, tau = fit_exgauss(r[keep]) if n >= min_trials else (np.nan,) * 3
        rows += [dict(subject=str(sb), session=str(ses), task=str(tk), modality=modality, measure=m, value=v)
                 for m, v in zip(EXG_MEASURES, (mu, sigma, tau, float(n)))]
    if not rows:
        raise ValueError("No trials left after filtering by task.")
    return pd.DataFrame(rows)
