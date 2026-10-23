"""Multilevel VAR(1): a group network, person deviations from it, and a between-person network.

Each outcome i is a separate linear mixed model on the stacked lagged pairs of
all people,

    y_{i,pt} = b_{0,i} + u_{0,ip} + sum_j (A_ij + u_{ij,p}) (y_{j,p,t-1} - ybar_{j,p}) + e_{i,pt},

fitted with :func:`wnirs.analysis.fit_mixed` (REML) with a random intercept and
a random slope for every lagged predictor per person. The fixed effects
``A`` are the group temporal network, ``A + u_p`` (with u_p the BLUPs) the
person-specific networks, shrunk towards ``A`` in proportion to how little each
person's own data say.

Within-person centring and the Nickell bias. Centring lagged predictors on the
person's mean separates within-person dynamics from stable between-person
differences: without it a person who is high on everything makes "high
yesterday" look like it predicts "high today". The price is that the person
mean contains the outcome's future, which biases autoregressive effects
downward by about -(1 + a)/(T - 1) (Nickell, 1981): -0.07 at T = 20, -0.03 at
T = 50 for a = 0.3. Cross-lagged effects are biased far less. The bias
shrinks with T, not with the number of people, so pooling many short series
does not remove it; latent-mean-centred Bayesian models or bias-corrected GMM
are the alternatives when T is very small. Pairs are lag-respecting: a gap
removes the pairs that straddle it.

The *between-person* network is the partial correlation matrix of people's
raw means: how stable levels covary across people, which says nothing about
how any one person's variables move together over time.
The *contemporaneous* network is the partial correlation of the pooled
within-person residuals after removing fixed and person-specific lagged effects.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from wnirs.analysis import MixedFit, fit_mixed
from wnirs.analysis.mixed import RandomTerm

from ._common import DataWarning, InsufficientDataError, lagged_design, partial_correlation
from .prepare import Panel


@dataclass
class MLVARResult:
    """Multilevel VAR(1) estimates.

    Attributes
    ----------
    fixed, fixed_se, fixed_p : ndarray (K, K)
        Group temporal network ``[target, source]`` with REML standard errors
        and t-test p values on the residual degrees of freedom (liberal when
        there are few people; the person count, not the pair count, limits
        precision of a fixed effect with a random slope).
    random_sd : ndarray (K, K)
        Between-person SD of each lagged effect: how much people differ.
    person : dict subject -> ndarray (K, K)
        Fixed + BLUP person-specific temporal networks.
    contemporaneous, between : ndarray (K, K)
        Partial-correlation networks (see module notes).
    fits : list of MixedFit
        One per outcome, for anything not summarised here.
    """
    variables: list[str]
    fixed: np.ndarray
    fixed_se: np.ndarray
    fixed_p: np.ndarray
    random_sd: np.ndarray
    person: dict[str, np.ndarray]
    intercept_sd: np.ndarray
    contemporaneous: np.ndarray
    between: np.ndarray | None
    fits: list[MixedFit]
    n_persons: int
    n_obs: int

    def fixed_table(self) -> pd.DataFrame:
        """Tidy group network: source, target, coef, se, p, random_sd."""
        K = len(self.variables)
        tgt, src = np.meshgrid(np.arange(K), np.arange(K), indexing="ij")
        v = np.asarray(self.variables)
        return pd.DataFrame({"source": v[src.ravel()], "target": v[tgt.ravel()], "coef": self.fixed.ravel(),
                             "se": self.fixed_se.ravel(), "p": self.fixed_p.ravel(),
                             "random_sd": self.random_sd.ravel()})

    def person_table(self) -> pd.DataFrame:
        """Tidy person-specific networks: subject, source, target, coef."""
        K = len(self.variables)
        tgt, src = np.meshgrid(np.arange(K), np.arange(K), indexing="ij")
        v = np.asarray(self.variables)
        return pd.concat([pd.DataFrame({"subject": s, "source": v[src.ravel()], "target": v[tgt.ravel()],
                                        "coef": A.ravel()}) for s, A in self.person.items()], ignore_index=True)


def _random_block(codes: np.ndarray, W: np.ndarray, name: str) -> RandomTerm:
    """(W | person) with a full covariance over W's columns, columns level-major."""
    n, q = W.shape
    g = codes.max() + 1
    rows = np.repeat(np.arange(n), q)
    cols = (codes[:, None] * q + np.arange(q)).ravel()
    return RandomTerm(name, sparse.csr_matrix((W.ravel(), (rows, cols)), shape=(n, g * q)), q)


def _blups(y: np.ndarray, X: np.ndarray, terms: list[RandomTerm], fit: MixedFit) -> list[np.ndarray]:
    """Conditional modes of the random effects, one (levels, n_effects) array per term.

    b = Lambda (U'U + I)^{-1} U'(y - X beta) with U = Z Lambda and
    Lambda Lambda' = Psi / sigma^2; any square-root factor gives the same b,
    and this form stays valid when a variance is estimated at zero.
    """
    facs = []
    for t in terms:
        w, Q = np.linalg.eigh(fit.psi[t.name] / fit.sigma2)
        T = Q * np.sqrt(np.clip(w, 0, None))
        facs.append(sparse.kron(sparse.identity(t.Z.shape[1] // t.n_effects), T))
    Lam = sparse.block_diag(facs, format="csc")
    U = (sparse.hstack([t.Z for t in terms]).tocsc() @ Lam).toarray()
    u = np.linalg.solve(U.T @ U + np.eye(U.shape[1]), U.T @ (y - X @ fit.beta))
    b = Lam @ u
    out, k = [], 0
    for t in terms:
        m = t.Z.shape[1]
        out.append(b[k:k + m].reshape(-1, t.n_effects))
        k += m
    return out


def fit_mlvar(panel: Panel, *, correlated: bool = True, method: str = "reml",
              min_persons: int = 5) -> MLVARResult:
    """Fit a multilevel VAR(1) to a panel.

    Parameters
    ----------
    panel : Panel
        From :func:`~precisionwear.dynamics.make_panel`. Standardising within
        person puts all lagged effects on one scale but makes the between
        network meaningless unless built from raw means, which is what is
        used (``PersonSeries.means``).
    correlated : bool
        Full covariance among each outcome's random intercept and slopes
        (``(1 + x1 + ... | person)``) or independent ones (``||``). The full
        model has (K+1)(K+2)/2 covariance parameters per outcome; with fewer
        than ~30 people independent effects are the safer choice.
    method : "reml" or "ml"
    min_persons : int
        Refuse with fewer people: a random-slope variance from 3 people is
        not an estimate.

    Raises
    ------
    InsufficientDataError
        Fewer than ``min_persons`` people with lagged pairs.
    """
    K = len(panel.variables)
    blocks = []
    for s in panel:
        Y, X, _ = lagged_design(s.values, 1)
        if len(Y):
            blocks.append((s, Y, X - np.nanmean(s.values, 0)))
    if len(blocks) < min_persons:
        raise InsufficientDataError(f"{len(blocks)} people have lagged pairs; a multilevel VAR needs at least "
                                    f"{min_persons} to estimate between-person variation in lagged effects")
    if len(blocks) < 20:
        warnings.warn(f"{len(blocks)} people: random-slope variances and fixed-effect p values are unreliable "
                      "below ~20", DataWarning, stacklevel=2)
    Y = np.vstack([b[1] for b in blocks])
    Xw = np.vstack([b[2] for b in blocks])
    codes = np.concatenate([np.full(len(b[1]), k) for k, b in enumerate(blocks)])
    W = np.hstack([np.ones((len(Y), 1)), Xw])
    terms = ([_random_block(codes, W, "person")] if correlated else
             [_random_block(codes, W[:, [e]], f"person_{e}") for e in range(K + 1)])
    fixed, se, pv, rsd = (np.empty((K, K)) for _ in range(4))
    isd = np.empty(K)
    person_dev = np.zeros((len(blocks), K, K))
    resid = np.empty_like(Y)
    fits = []
    for i in range(K):
        f = fit_mixed(Y[:, i], W, terms, method=method)
        if not f.converged:
            warnings.warn(f"mixed model for {panel.variables[i]} did not converge", RuntimeWarning, stacklevel=2)
        fits.append(f)
        fixed[i], se[i], pv[i] = f.beta[1:], f.se[1:], f.pval[1:]
        var = (np.diag(f.psi["person"]) if correlated
               else np.array([f.psi[f"person_{e}"][0, 0] for e in range(K + 1)]))
        rsd[i], isd[i] = np.sqrt(var[1:]), np.sqrt(var[0])
        b = np.hstack(_blups(Y[:, i], W, terms, f))           # (persons, K+1)
        person_dev[:, i, :] = b[:, 1:]
        resid[:, i] = Y[:, i] - W @ f.beta - np.einsum("nk,nk->n", W, b[codes])
    means = np.array([b[0].means for b in blocks])
    between = partial_correlation(np.cov(means.T)) if len(blocks) > K + 1 else None
    if between is None:
        warnings.warn("too few people for a between-person partial-correlation network", DataWarning, stacklevel=2)
    return MLVARResult(variables=list(panel.variables), fixed=fixed, fixed_se=se, fixed_p=pv, random_sd=rsd,
                       person={b[0].subject: fixed + d for b, d in zip(blocks, person_dev)},
                       intercept_sd=isd, contemporaneous=partial_correlation(np.cov(resid.T)),
                       between=between, fits=fits, n_persons=len(blocks), n_obs=len(Y))
