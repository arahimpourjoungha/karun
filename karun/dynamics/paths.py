"""Hypothesised cross-modal lagged chains, tested per person and pooled.

A chain such as "poor sleep (wristband) on day t -> stress (EMA) on day t+1 ->
lower prefrontal activation (fNIRS) on day t+2" is a sequence of lagged links.
Each link ``source_{t-lag} -> target_t`` is estimated within person by

    target_t = c + phi target_{t-1} + b source_{t-lag} + e_t

(the autoregressive control keeps the target's own inertia from posing as an
effect of a slowly varying source). The chain's *indirect* effect is the
product of its link coefficients.

Inference uses circular-shift surrogates: the source series is rotated
against the target by every admissible shift, which keeps both series'
autocorrelation and missingness but breaks their alignment. Ordinary t tests
on autocorrelated, short series reject far too often; rotation does not
assume independence between time points. A chain is called supported only if
every link is (intersection-union test, the joint-significance test of
mediation), so the chain p value is the largest link p value. Pooled tests
average person-specific coefficients and rotate every person independently,
so their resolution grows with the number of people even when each series is
too short for a person-level p below .05.

None of this establishes mediation in the causal sense: a common cause with
the right lag structure produces the same pattern.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from ._common import SmallSampleWarning
from .prepare import Panel, _resolve


@dataclass
class ChainResult:
    """Per-person and pooled tests of a lagged chain.

    Attributes
    ----------
    links : DataFrame
        One row per person x link: subject, link, source, target, lag, coef,
        t, n (pairs), p (circular-shift).
    persons : DataFrame
        subject, indirect (product of link coefficients), p_chain (max link p).
    pooled : DataFrame
        link, source, target, lag, mean_coef, n_persons, p.
    indirect : float
        Mean over people of the person-specific indirect effects.
    p_chain : float
        Pooled intersection-union p value (max of pooled link p values).
    """
    links: pd.DataFrame
    persons: pd.DataFrame
    pooled: pd.DataFrame
    indirect: float
    p_chain: float


def _link_stats(src: np.ndarray, tgt: np.ndarray, lag: int, control: bool) -> tuple[float, float, int]:
    """OLS coefficient and t of src_{t-lag} on tgt_t (with tgt_{t-1} if control)."""
    T = tgt.size
    t = np.arange(max(lag, 1 if control else 0), T)
    cols = [src[t - lag]] + ([tgt[t - 1]] if control else [])
    X = np.column_stack([np.ones(t.size), *cols])
    y = tgt[t]
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    X, y = X[ok], y[ok]
    n, q = X.shape
    if n < q + 3:
        return np.nan, np.nan, n
    G = np.linalg.pinv(X.T @ X)
    b = G @ X.T @ y
    r = y - X @ b
    se = np.sqrt(r @ r / (n - q) * G[1, 1])
    return float(b[1]), float(b[1] / se) if se > 0 else np.nan, n


def lagged_chain(panel: Panel, chain: Sequence[str], lags: int | Sequence[int] = 1, *,
                 control_autoregression: bool = True, n_surrogates: int = 2000, min_shift: int = 3,
                 rng: np.random.Generator | int | None = None) -> ChainResult:
    """Test a chain ``chain[0] -> chain[1] -> ...`` with given lags, per person and pooled.

    Parameters
    ----------
    panel : Panel
        Within-person standardised series (``make_panel(..., standardise=True)``)
        make coefficients comparable across people, which the pooled mean needs.
    chain : sequence of str
        Variable names in causal order, at least two.
    lags : int or sequence of int
        Lag of each link (``len(chain) - 1`` values); ``[1, 1]`` tests
        ``A_t -> B_{t+1} -> C_{t+2}``.
    n_surrogates : int
        Draws for the pooled null (each draw rotates every person's source
        independently). Person-level nulls use every admissible shift.
    min_shift : int
        Smallest rotation; shifts near 0 or T reproduce the observed
        alignment of autocorrelated series and make the test conservative.

    Returns
    -------
    ChainResult
    """
    names = list(panel.variables)
    idx = [names.index(c) for c in _resolve(names, chain)]
    if len(idx) < 2:
        raise ValueError("a chain needs at least two variables")
    lags = [lags] * (len(idx) - 1) if np.isscalar(lags) else list(lags)
    if len(lags) != len(idx) - 1:
        raise ValueError(f"{len(idx) - 1} links need {len(idx) - 1} lags, got {len(lags)}")
    rng = np.random.default_rng(rng)
    rows, null_coefs = [], {}
    for k, (a, b, lag) in enumerate(zip(idx[:-1], idx[1:], lags)):
        for s in panel:
            src, tgt = s.values[:, a], s.values[:, b]
            coef, t, n = _link_stats(src, tgt, lag, control_autoregression)
            shifts = np.arange(min_shift, s.T - min_shift + 1)
            if not np.isfinite(coef) or shifts.size == 0:
                continue
            sur = np.array([_link_stats(np.roll(src, sh), tgt, lag, control_autoregression)[:2] for sh in shifts])
            sur = sur[np.isfinite(sur).all(1)]
            p = (1 + np.sum(np.abs(sur[:, 1]) >= abs(t))) / (1 + len(sur))
            rows.append(dict(subject=s.subject, link=k, source=names[a], target=names[b], lag=lag,
                             coef=coef, t=t, n=n, p=p, n_shifts=len(sur)))
            null_coefs[(k, s.subject)] = sur[:, 0]
    links = pd.DataFrame(rows)
    if links.empty:
        raise ValueError("no person has enough complete pairs for any link of the chain")
    if (links.n_shifts < 19).any():
        warnings.warn("some people have fewer than 19 admissible shifts; their person-level p values cannot "
                      "fall below .05 (pooled tests are unaffected)", SmallSampleWarning, stacklevel=2)
    pooled = []
    for k, g in links.groupby("link"):
        obs = g.coef.mean()
        draws = np.column_stack([rng.choice(null_coefs[(k, sid)], n_surrogates) for sid in g.subject]).mean(1)
        pooled.append(dict(link=k, source=g.source.iloc[0], target=g.target.iloc[0], lag=g.lag.iloc[0],
                           mean_coef=obs, n_persons=len(g),
                           p=(1 + np.sum(np.abs(draws) >= abs(obs))) / (1 + n_surrogates)))
    pooled = pd.DataFrame(pooled)
    wide = links.pivot(index="subject", columns="link", values="coef").dropna()
    pmax = links.pivot(index="subject", columns="link", values="p").loc[wide.index].max(axis=1)
    persons = pd.DataFrame({"subject": wide.index, "indirect": wide.prod(axis=1).to_numpy(),
                            "p_chain": pmax.to_numpy()})
    p_chain = float(pooled.p.max()) if len(pooled) == len(idx) - 1 else np.nan
    return ChainResult(links=links.drop(columns="n_shifts"), persons=persons, pooled=pooled,
                       indirect=float(persons.indirect.mean()) if len(persons) else np.nan, p_chain=p_chain)
