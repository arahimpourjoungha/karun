"""How wrong would MAR have to be to change the conclusion? Delta-adjusted multiple imputation.

Every analysis of incomplete data assumes something untestable about the
missing values. Under MAR, a mixed model fitted to the observed values
predicts the missing ones from what is known about the person and the
occasion. A pattern-mixture sensitivity analysis (Little 1993, JASA
88:125-134) asks what happens if the missing values are systematically
different from those predictions by ``delta``:

1. fit the imputation model to the observed data under MAR (a mixed model
   with the person as group, :func:`~precisionwear.longitudinal.fit_named`);
2. draw ``m`` imputations from its approximate posterior predictive
   distribution: fixed effects from their sampling distribution, residual
   variance from its scaled inverse chi-square, each person's random effects
   from their conditional distribution given that person's observed values,
   then a residual;
3. add ``delta`` to every imputed value (or to those in a chosen subset, e.g.
   the treatment phase only);
4. run the analysis of interest, a user callable, on each completed data
   set and pool the results with Rubin's rules (Rubin 1987; small-sample df
   of Barnard & Rubin 1999, Biometrika 86:948-955);
5. repeat over a grid of deltas. The **tipping point** is the delta at which
   the conclusion changes (Ratitch, O'Kelly & Tosiello 2013, Pharm Stat
   12:337-347).

The answer is not a corrected estimate. It is a map from an assumption
(how much worse, in outcome units, the unseen values are than MAR predicts)
to a conclusion, which a reader can hold against what is plausible: if EMA
prompts are skipped when stressed, a tipping point of +0.1 scale points is
fragile and one of +3 points is robust.

Approximations, stated: the random-effect covariance is held at its REML
estimate rather than drawn (so between-person uncertainty is slightly
understated with few people), and residuals are drawn independently, so the
imputations do not use the serial dependence of neighbouring occasions. Put
any variable the missingness depends on (see :mod:`.diagnostics`) into
``fixed`` so that MAR is plausible at ``delta = 0``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from ..longitudinal.mixed import fit_named

Analysis = Callable[[pd.DataFrame], tuple]


def rubin_pool(estimates: Sequence[float], variances: Sequence[float], df_complete: float | None = None,
               ci: float = 0.95) -> dict:
    """Pool ``m`` completed-data estimates and their variances by Rubin's rules.

    ``T = W + (1 + 1/m) B`` with W the mean within-imputation variance and B
    the between-imputation variance. The df is Rubin's (1987)
    ``(m - 1) / lambda^2``, combined with the complete-data df by Barnard &
    Rubin (1999) when ``df_complete`` is given. ``fmi`` is the fraction of
    missing information ``lambda = (1 + 1/m) B / T`` (its large-sample form).
    """
    q = np.asarray(estimates, float)
    u = np.asarray(variances, float)
    m = q.size
    if m < 2:
        raise ValueError("Rubin's rules need at least two imputations.")
    qbar, W, B = q.mean(), u.mean(), q.var(ddof=1)
    T = W + (1 + 1 / m) * B
    lam = (1 + 1 / m) * B / T if T > 0 else 0.0
    df = (m - 1) / lam**2 if lam > 0 else np.inf
    if df_complete is not None and np.isfinite(df_complete):
        df_obs = (df_complete + 1) / (df_complete + 3) * df_complete * (1 - lam)
        df = 1 / (1 / df + 1 / df_obs) if np.isfinite(df) else df_obs
    se = np.sqrt(T)
    h = stats.t.ppf(0.5 + ci / 2, df) * se
    return dict(estimate=qbar, se=se, df=df, low=qbar - h, high=qbar + h, fmi=lam, within=W, between=B)


@dataclass
class DeltaSensitivity:
    """Result of :func:`delta_adjusted_mi`.

    Attributes
    ----------
    table : DataFrame
        One row per delta: delta, estimate, se, df, low, high, p (against
        ``null``), fmi, significant.
    tipping_point : dict
        ``{"below": d1, "above": d2}``: the nearest deltas below and above 0
        at which the CI's relation to ``null`` changes (linear interpolation
        between grid points); None when it does not change within the grid.
    null : float
    sigma : float
        Residual SD of the imputation model: a natural unit for delta.
    n_missing : int
    m : int
    """
    table: pd.DataFrame
    tipping_point: dict
    null: float
    sigma: float
    n_missing: int
    m: int

    @property
    def mar(self) -> pd.Series:
        """The row at delta = 0 (the MAR analysis), or the delta closest to it."""
        return self.table.iloc[int(np.argmin(np.abs(self.table["delta"].to_numpy())))]

    def plot(self, ax=None, *, truth: float | None = None):
        """Pooled estimate and CI against delta, the null and (when known) the truth."""
        from ..viz import style
        if ax is None:
            _, ax = style.figure(1, 1, width=style.WIDTH / 2)
        T = self.table
        style.band(ax, T["delta"], T["low"], T["high"], style.SERIES[0])
        ax.plot(T["delta"], T["estimate"], color=style.SERIES[0], label="pooled estimate")
        ax.axhline(self.null, color=style.INK_MUTED, lw=0.8, label="null")
        if truth is not None:
            ax.axhline(truth, color=style.TRUTH, ls="--", lw=0.8, label="truth")
        for v in self.tipping_point.values():
            if v is not None:
                ax.axvline(v, color=style.SERIES[1], ls=":", lw=0.9)
        ax.set_xlabel("delta (shift of imputed values)")
        ax.set_ylabel("estimate")
        return ax


def impute_mar(data: pd.DataFrame, *, value: str = "value", fixed: Sequence[str] = (), subject: str = "subject",
               random_slope: str | None = None, m: int = 20,
               rng: np.random.Generator | int | None = None) -> tuple[np.ndarray, np.ndarray, float]:
    """``m`` MAR imputations of the missing ``value`` rows from a mixed model (module docstring).

    Returns the imputed values (``m x n_missing``), the boolean mask of
    missing rows of ``data`` and the imputation model's residual SD.
    """
    rng = np.random.default_rng(rng)
    fixed = list(fixed)
    d = data.reset_index(drop=True)
    if d[fixed].isna().any().any():
        raise ValueError("Predictors of the imputation model must be fully observed.")
    miss = d[value].isna().to_numpy()
    if not miss.any():
        raise ValueError(f"{value!r} has no missing values to impute.")
    obs = d.loc[~miss]
    fit = fit_named(obs, value, fixed, group=subject, slope=random_slope)
    X = np.column_stack([np.ones(len(d))] + [d[c].to_numpy(float) for c in fixed])
    Z = np.column_stack([np.ones(len(d))] + ([d[random_slope].to_numpy(float)] if random_slope else []))
    y = d[value].to_numpy(float)
    beta = fit.coefficients["estimate"].to_numpy(float)
    if fit.kind == "mixed":
        cov = np.asarray(fit.model.cov_beta)
        Psi = fit.random[subject].to_numpy(float)
    else:
        Xo = X[~miss]
        cov = fit.sigma2 * np.linalg.inv(Xo.T @ Xo)
        Psi = np.zeros((Z.shape[1], Z.shape[1]))
    nu = max(fit.n_obs - X.shape[1], 1)
    groups = d[subject].astype(str).to_numpy()
    idx = {g: np.flatnonzero(groups == g) for g in np.unique(groups)}
    Psi_inv = np.linalg.pinv(Psi)
    out = np.empty((m, int(miss.sum())))
    L = np.linalg.cholesky(cov + 1e-12 * np.eye(cov.shape[0]))
    for j in range(m):
        b = beta + L @ rng.standard_normal(beta.size)
        s2 = fit.sigma2 * nu / rng.chisquare(nu)
        yhat = X @ b
        for g, ix in idx.items():
            o = ix[~miss[ix]]
            mis = ix[miss[ix]]
            if not mis.size:
                continue
            Zo = Z[o]
            C = np.linalg.pinv(Zo.T @ Zo / s2 + Psi_inv) if Psi.any() else np.zeros_like(Psi)
            mu = C @ Zo.T @ (y[o] - yhat[o]) / s2 if o.size else np.zeros(Z.shape[1])
            u = rng.multivariate_normal(mu, (C + C.T) / 2, method="eigh") if Psi.any() else mu
            yhat[mis] = yhat[mis] + Z[mis] @ u
        out[j] = yhat[miss] + np.sqrt(s2) * rng.standard_normal(int(miss.sum()))
    return out, miss, float(np.sqrt(fit.sigma2))


def delta_adjusted_mi(data: pd.DataFrame, analysis: Analysis, *, deltas: Sequence[float],
                      value: str = "value", fixed: Sequence[str] = (), subject: str = "subject",
                      random_slope: str | None = None, shift: str | None = None, m: int = 20,
                      null: float = 0.0, ci: float = 0.95,
                      rng: np.random.Generator | int | None = None) -> DeltaSensitivity:
    """Pattern-mixture sensitivity analysis: the pooled result as a function of delta.

    Parameters
    ----------
    data : DataFrame
        One row per scheduled occasion with ``value`` (NaN when missing),
        ``subject`` and the ``fixed`` predictors of the imputation model.
    analysis : callable
        ``analysis(completed_df) -> (estimate, se)`` or ``(estimate, se, df)``;
        receives a copy of ``data`` with ``value`` filled in and a boolean
        ``imputed`` column. The df, when given, is the complete-data df used
        by the Barnard-Rubin correction.
    deltas : sequence of float
        Shifts added to the imputed values, in units of ``value``; include 0
        (MAR). ``result.sigma`` converts to residual-SD units.
    shift : str, optional
        Boolean column restricting the shift to some imputed rows (e.g.
        ``"treated"``: only missing treatment-phase values are worse than
        MAR predicts); default every imputed row.
    random_slope : str, optional
        A ``fixed`` column that also gets a random slope by subject.
    m : int
        Imputations; the same ``m`` imputations are shifted by every delta,
        so differences between deltas are not imputation noise.
    null : float
        Reference value for p and for the tipping point.

    Returns
    -------
    DeltaSensitivity
    """
    imps, miss, sigma = impute_mar(data, value=value, fixed=fixed, subject=subject, random_slope=random_slope,
                                   m=m, rng=rng)
    d = data.reset_index(drop=True).copy()
    d["imputed"] = miss
    mask = np.ones(int(miss.sum()), bool) if shift is None else d.loc[miss, shift].astype(bool).to_numpy()
    rows = []
    for delta in sorted(set(float(x) for x in deltas)):
        res = []
        for j in range(m):
            c = d.copy()
            c.loc[miss, value] = imps[j] + delta * mask
            res.append(tuple(analysis(c)))
        est = [r[0] for r in res]
        var = [r[1] ** 2 for r in res]
        dfc = res[0][2] if len(res[0]) > 2 else None
        p = rubin_pool(est, var, dfc, ci)
        p["p"] = float(2 * stats.t.sf(abs(p["estimate"] - null) / p["se"], p["df"]))
        rows.append(dict(delta=delta) | p)
    T = pd.DataFrame(rows)
    T["significant"] = (T["low"] > null) | (T["high"] < null)
    return DeltaSensitivity(T[["delta", "estimate", "se", "df", "low", "high", "p", "fmi", "significant"]],
                            tipping_points(T, null), null, sigma, int(miss.sum()), m)


def tipping_points(table: pd.DataFrame, null: float = 0.0) -> dict:
    """Nearest deltas below and above 0 where the CI starts or stops excluding ``null``.

    The distance ``h = max(low - null, null - high)`` is positive exactly
    when the interval excludes the null; the tipping point is where ``h``
    crosses zero, interpolated linearly between neighbouring deltas.
    """
    T = table.sort_values("delta").reset_index(drop=True)
    d = T["delta"].to_numpy(float)
    h = np.maximum(T["low"] - null, null - T["high"]).to_numpy(float)
    i0 = int(np.argmin(np.abs(d)))
    out = {"below": None, "above": None}
    for side, rng_ in (("above", range(i0, len(d) - 1)), ("below", range(i0, 0, -1))):
        for i in rng_:
            j = i + 1 if side == "above" else i - 1
            if (h[i] > 0) != (h[j] > 0):
                out[side] = float(d[i] + (d[j] - d[i]) * h[i] / (h[i] - h[j]))
                break
    return out
