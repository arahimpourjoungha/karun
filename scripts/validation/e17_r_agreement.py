"""E17. Numerical agreement with established R implementations.

Design
------
E1-E16 test estimators against planted truth, which shows they are calibrated
but cannot separate a correct implementation of the stated model from a
slightly different model that happens to recover the same truth. E17 fits the
same synthetic data sets with precisionwear and with the reference R
implementation of the same model, and reports how far the two answers are
apart. Agreement to optimiser tolerance means the package fits the model it
says it fits.

Cases (one data set per replicate, fixed seeds):

* ``lmm_slope``: random intercept and slope, 12 people x 20 sessions, REML;
  :func:`fit_named` vs ``lme4::lmer``.
* ``lmm_car1`` / ``lmm_ar1``: random intercept with continuous-time AR(1)
  residuals on irregular calendar times (the E13 generator, rho = 0.6) or
  discrete AR(1) on the session order, 10 x 30, REML; :func:`fit_named` vs
  ``nlme::lme`` with ``corCAR1`` / ``corAR1``.
* ``gls_hetero``: one person, 60 sessions, log residual variance linear in a
  covariate, REML and ML; :func:`fit_heteroscedastic` vs ``nlme::gls`` with
  ``varExp``.
* ``lmm_hetero``: the same with a random intercept (the MELS model without
  a random scale), 10 x 30, ML; :func:`fit_mels` (``random_scale=False``) vs
  ``nlme::lme`` with ``varExp``.
* ``var1``: person-specific VAR(1), 3 variables, 60 steps; :func:`fit_var`
  vs ``vars::VAR``.
* ``mlvar``: multilevel VAR(1), 20 people x 40 steps, 2 variables, correlated
  and independent random effects, on the design precisionwear builds (lagged
  predictors centred on the person mean); :func:`fit_mlvar` vs ``lme4::lmer``.
* ``gtheory``: persons x sessions x elements, 8 x 10 x 30, REML variance
  components; ``wnirs.analysis.gtheory`` vs ``lme4::lmer`` with crossed
  random effects.
* ``icc``: ICC(2,1), 30 targets x 4 occasions; ``wnirs`` vs ``psych::ICC``.

Reported per case and quantity: the largest absolute and relative difference
over replicates. A quantity agrees when the relative difference is below
1e-3 or the absolute difference below 1e-4 (for values near zero).

Requires R (``Rscript`` on the path) with nlme, lme4, vars and psych; a
missing R is reported, not an error.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import _common as C
from _common import style

NAME = "e17_r_agreement"
TITLE = "Agreement with reference R implementations"
OUTPUTS = {
    "e17_r_agreement.pdf/.png": "Figure E17: per model, the largest relative difference from the R fit "
                                "for estimates, standard errors and log-likelihood, on a log scale.",
    "e17_values.csv": "Per case x replicate x quantity: precisionwear value, R value, absolute and relative "
                      "difference.",
    "e17_summary.csv": "Per case x quantity: R function, replicates, largest absolute and relative difference, "
                       "agreement flag.",
}
R_SCRIPT = Path(__file__).resolve().parent / "r" / "e17_reference.R"
REFERENCE = {"lmm_slope": "lme4::lmer", "lmm_car1": "nlme::lme + corCAR1", "lmm_ar1": "nlme::lme + corAR1",
             "gls_hetero": "nlme::gls + varExp", "lmm_hetero": "nlme::lme + varExp", "var1": "vars::VAR",
             "mlvar": "lme4::lmer", "gtheory": "lme4::lmer (crossed)", "icc": "psych::ICC"}
REL_TOL, ABS_TOL = 1e-3, 1e-4
LL_TOL = 1e-4
CONVENTION = {("lmm_hetero", "se_x"): "SE convention: precisionwear uses the observed information of all "
                                      "parameters, nlme conditions on the variance parameters"}


def _loglik_of(case: str, q: str) -> str | None:
    """The likelihood that a quantity was estimated under (None for closed-form cases)."""
    if case in ("lmm_slope", "lmm_car1", "lmm_ar1", "lmm_hetero"):
        return "loglik"
    if case == "gls_hetero":
        return q.split("_")[0] + "_loglik"
    if case == "mlvar":
        cor, _, ij = q.split("_")
        return f"{cor}_loglik_{ij[0]}"
    return None


def explain(v: pd.DataFrame) -> pd.DataFrame:
    """Per row: which side reached the higher likelihood (the better optimum)."""
    ll = v[v.quantity.str.contains("loglik")].set_index(["case", "rep", "quantity"])
    gap = []
    for c, r, q in zip(v.case, v.rep, v.quantity):
        k = _loglik_of(c, q)
        gap.append(np.nan if k is None or "loglik" in q else float(ll.loc[(c, r, k), "py"] - ll.loc[(c, r, k), "r"]))
    return v.assign(loglik_py_minus_r=gap)
GAPS, GAP_P = np.array([1, 2, 3, 7]), np.array([0.6, 0.2, 0.1, 0.1])


# ---------------------------------------------------------------- generators
def gen_lmm_slope(rng):
    rows = []
    for s in range(12):
        u, b = rng.normal(0, 1), rng.normal(0, 0.3)
        for t in range(20):
            x = rng.normal()
            rows.append(dict(subject=f"s{s:02d}", x=x, y=u + (0.5 + b) * x + rng.normal()))
    return pd.DataFrame(rows)


def gen_lmm_serial(rng, rho=0.6):
    rows = []
    for s in range(10):
        t = np.cumsum(np.r_[0, rng.choice(GAPS, 29, p=GAP_P)]).astype(float)
        e = np.empty(t.size)
        e[0] = rng.normal()
        for j in range(1, t.size):
            a = rho ** (t[j] - t[j - 1])
            e[j] = a * e[j - 1] + np.sqrt(1 - a * a) * rng.normal()
        u, x = rng.normal(0, np.sqrt(0.5)), rng.normal(size=t.size)
        for j in range(t.size):
            rows.append(dict(subject=f"s{s:02d}", time=t[j], order=j + 1, x=x[j], y=u + 0.3 * x[j] + e[j]))
    return pd.DataFrame(rows)


def gen_hetero(rng, n_subj, n_sess):
    rows = []
    for s in range(n_subj):
        u = rng.normal(0, 1) if n_subj > 1 else 0.0
        for _ in range(n_sess):
            x, z = rng.normal(), rng.normal()
            rows.append(dict(subject=f"s{s:02d}", x=x, z=z, y=u + 0.5 * x + np.exp(0.3 * z) * rng.normal()))
    return pd.DataFrame(rows)


A_TRUE = np.array([[0.4, 0.2, 0.0], [0.0, 0.3, -0.2], [0.1, 0.0, 0.35]])


def gen_var(rng, T=60, A=A_TRUE):
    K = A.shape[0]
    Y = np.zeros((T + 50, K))
    for t in range(1, T + 50):
        Y[t] = A @ Y[t - 1] + rng.normal(size=K)
    return Y[50:]


def gen_mlvar(rng, n=20, T=40):
    A = np.array([[0.3, 0.15], [-0.1, 0.25]])
    out = []
    for s in range(n):
        As = A + rng.normal(0, 0.08, A.shape)
        out.append((f"s{s:02d}", gen_var(rng, T, As) + rng.normal(0, 1, 2)))
    return out


def gen_gtheory(rng, n_p=8, n_s=10, n_e=30):
    var = dict(person=0.5, personSession=0.3, channel=0.4, personChannel=0.2)
    c = rng.normal(0, np.sqrt(var["channel"]), n_e)
    sessions = []
    for p in range(n_p):
        pp, pc = rng.normal(0, np.sqrt(var["person"])), rng.normal(0, np.sqrt(var["personChannel"]), n_e)
        for s in range(n_s):
            ps = rng.normal(0, np.sqrt(var["personSession"]))
            sessions.append((f"p{p}", f"{s + 1:02d}", pp + ps + c + pc + rng.normal(0, 1, n_e)))
    return sessions


def gen_icc(rng, n=30, k=4):
    return rng.normal(0, 1, (n, 1)) + rng.normal(0, 0.3, (1, k)) + rng.normal(0, 0.7, (n, k))


# ------------------------------------------------------------- python fits
def py_case(case: str, rep: int, seed: int, data_dir: Path) -> list[dict]:
    from precisionwear.dynamics import fit_mlvar, fit_var, make_panel
    from precisionwear.longitudinal import fit_heteroscedastic, fit_mels, fit_named

    rng = np.random.default_rng(seed)
    out: list[dict] = []

    def put(q, v):
        out.append(dict(case=case, rep=rep, quantity=q, py=float(v)))

    def coef(tab, term, col="estimate", sub=None):
        m = tab.term == term if sub is None else (tab.term == term) & (tab.submodel == sub)
        return float(tab.loc[m, col].iloc[0])

    path = data_dir / f"{case}_{rep:03d}.csv"
    if case == "lmm_slope":
        d = gen_lmm_slope(rng)
        f = fit_named(d, "y", ["x"], group="subject", slope="x")
        for t in ("intercept", "x"):
            put(f"beta_{t}", coef(f.coefficients, t)); put(f"se_{t}", coef(f.coefficients, t, "se"))
        R = f.random["subject"]
        put("var_intercept", R.loc["intercept", "intercept"]); put("var_x", R.loc["x", "x"])
        put("cov_intercept_x", R.loc["intercept", "x"]); put("sigma2", f.sigma2); put("loglik", f.loglik)
    elif case in ("lmm_car1", "lmm_ar1"):
        d = gen_lmm_serial(rng)
        res = "car1" if case == "lmm_car1" else "ar1"
        f = fit_named(d, "y", ["x"], group="subject", residual=res, time="time" if res == "car1" else "order")
        for t in ("intercept", "x"):
            put(f"beta_{t}", coef(f.coefficients, t)); put(f"se_{t}", coef(f.coefficients, t, "se"))
        put("var_intercept", np.asarray(f.random["subject"]).ravel()[0])
        put("sigma2", f.sigma2); put("rho", f.rho); put("loglik", f.loglik)
    elif case == "gls_hetero":
        d = gen_hetero(rng, 1, 60)
        for meth in ("reml", "ml"):
            f = fit_heteroscedastic(d, "y", ["x"], ["z"], method=meth)
            put(f"{meth}_beta_x", coef(f.coefficients, "x", sub="mean"))
            put(f"{meth}_se_x", coef(f.coefficients, "x", "se", "mean"))
            put(f"{meth}_scale_intercept", coef(f.coefficients, "intercept", sub="scale"))
            put(f"{meth}_scale_z", coef(f.coefficients, "z", sub="scale"))
            put(f"{meth}_loglik", f.loglik)
    elif case == "lmm_hetero":
        d = gen_hetero(rng, 10, 30)
        f = fit_mels(d, "y", ["x"], ["z"], group="subject", random_scale=False)
        put("beta_x", coef(f.coefficients, "x", sub="mean")); put("se_x", coef(f.coefficients, "x", "se", "mean"))
        sd = float(f.random.loc[f.random.parameter == "sd(intercept)", "estimate"].iloc[0])
        put("var_intercept", sd ** 2)
        put("scale_intercept", coef(f.coefficients, "intercept", sub="scale"))
        put("scale_z", coef(f.coefficients, "z", sub="scale")); put("loglik", f.loglik)
    elif case == "var1":
        Y = gen_var(rng)
        d = pd.DataFrame(Y, columns=["v1", "v2", "v3"])
        f = fit_var(Y, 1)
        for i in range(3):
            for j in range(3):
                put(f"coef_{i + 1}{j + 1}", f.coefs[0][i, j]); put(f"se_{i + 1}{j + 1}", f.se[0][i, j])
            put(f"intercept_{i + 1}", f.intercept[i])
    elif case == "mlvar":
        people = gen_mlvar(rng)
        long = pd.concat([pd.DataFrame({"subject": s, "order": np.arange(len(Y)), "y1": Y[:, 0], "y2": Y[:, 1]})
                          for s, Y in people], ignore_index=True)
        panel = make_panel(long, ["y1", "y2"], time="order")
        for cor in ("correlated", "independent"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                f = fit_mlvar(panel, correlated=cor == "correlated")
            for i in range(2):
                put(f"{cor}_loglik_{i + 1}", f.fits[i].loglik)
                for j in range(2):
                    put(f"{cor}_fixed_{i + 1}{j + 1}", f.fixed[i, j]); put(f"{cor}_se_{i + 1}{j + 1}", f.fixed_se[i, j])
        rows = []                       # the design fit_mlvar builds, for lmer
        for s, Y in people:
            m = Y.mean(0)
            rows.append(pd.DataFrame({"subject": s, "y1": Y[1:, 0], "y2": Y[1:, 1],
                                      "x1": Y[:-1, 0] - m[0], "x2": Y[:-1, 1] - m[1]}))
        d = pd.concat(rows, ignore_index=True)
    elif case == "gtheory":
        from wnirs.analysis import SessionMeasure
        from wnirs.analysis import gtheory as wg
        sess = gen_gtheory(rng)
        g = wg([SessionMeasure(subject=p, session=s, measure=v, task="t") for p, s, v in sess])[0]
        for k in ("person", "personSession", "channel", "personChannel", "residual"):
            put(f"var_{k}", g.var[k])
        d = pd.DataFrame([dict(person=p, person_session=f"{p}|{s}", element=e, person_element=f"{p}|{e}", y=y)
                          for p, s, v in sess for e, y in enumerate(v)])
    elif case == "icc":
        from wnirs.analysis.reliability import icc21
        M = gen_icc(rng)
        put("icc21", icc21(M))
        d = pd.DataFrame(M, columns=[f"o{j + 1}" for j in range(M.shape[1])])
    else:
        raise ValueError(case)
    d.to_csv(path, index=False, float_format="%.17g")
    return out


R_PACKAGES = ("nlme", "lme4", "vars", "psych")


def r_missing(rscript: str | None) -> str:
    """Why the R reference fits cannot run here ('' when they can)."""
    if rscript is None:
        return "Rscript not found"
    code = ("p <- c(" + ", ".join(f'"{p}"' for p in R_PACKAGES) + "); "
            "cat(p[!sapply(p, requireNamespace, quietly = TRUE)])")
    out = subprocess.run([rscript, "--vanilla", "-e", code], capture_output=True, text=True)
    gone = out.stdout.split() if out.returncode == 0 else list(R_PACKAGES)
    return f"R packages not installed: {', '.join(gone)}" if gone else ""


def _job(arg):
    return py_case(*arg)


def run(ctx: C.Context) -> dict:
    rscript = shutil.which("Rscript")
    missing = r_missing(rscript)
    if missing:
        print(f"E17 skipped: {missing}")
        return {"skipped": missing}
    n_rep = ctx.n(20, 3)
    with tempfile.TemporaryDirectory(prefix="e17_") as tmp:
        tmp = Path(tmp)
        jobs = [(case, r, 17_000 + 100 * k + r, tmp) for k, case in enumerate(REFERENCE) for r in range(n_rep)]
        py = pd.DataFrame([row for rows in ctx.map(_job, jobs) for row in rows])
        r_out = tmp / "r.csv"
        proc = subprocess.run([rscript, "--vanilla", str(R_SCRIPT), str(tmp), str(r_out)], capture_output=True,
                              text=True, env={**os.environ})
        if proc.returncode != 0:
            raise RuntimeError(f"R reference fits failed:\n{proc.stderr[-3000:]}")
        r = pd.read_csv(r_out).rename(columns={"value": "r"})
    v = py.merge(r, on=["case", "rep", "quantity"], how="outer")
    v["abs_diff"] = (v.py - v.r).abs()
    v["rel_diff"] = v.abs_diff / v.r.abs().clip(lower=1e-12)
    v = explain(v)
    v["agrees"] = (v.rel_diff < REL_TOL) | (v.abs_diff < ABS_TOL)
    ctx.table(v, "e17_values")

    s = (v.groupby(["case", "quantity"], sort=False)
         .agg(n=("abs_diff", "size"), max_abs=("abs_diff", "max"), max_rel=("rel_diff", "max"))
         .reset_index())
    s.insert(1, "reference", s.case.map(REFERENCE))
    s["agrees"] = (s.max_rel < REL_TOL) | (s.max_abs < ABS_TOL)
    bad = v[~v.agrees]

    def why(case, q):
        b = bad[(bad.case == case) & (bad.quantity == q)]
        if b.empty:
            return ""
        if (case, q) in CONVENTION:
            return CONVENTION[(case, q)]
        g = b.loglik_py_minus_r
        if g.isna().all():
            return "unexplained"
        parts = []
        if (g > LL_TOL).any():
            parts.append(f"R at a lower likelihood in {int((g > LL_TOL).sum())} data set(s)")
        if (g < -LL_TOL).any():
            parts.append(f"precisionwear at a lower likelihood in {int((g < -LL_TOL).sum())} data set(s)")
        if (g.abs() <= LL_TOL).any():
            parts.append(f"same likelihood (flat surface) in {int((g.abs() <= LL_TOL).sum())} data set(s)")
        return "; ".join(parts)

    s["n_disagree"] = [int(((bad.case == c) & (bad.quantity == q)).sum()) for c, q in zip(s.case, s.quantity)]
    s["explanation"] = [why(c, q) for c, q in zip(s.case, s.quantity)]
    ctx.table(s, "e17_summary")

    kind = np.select([s.quantity.str.contains("loglik"), s.quantity.str.contains("se_")],
                     ["log-likelihood", "standard errors"], "estimates")
    g = (s.assign(kind=kind).groupby(["case", "kind"], sort=False).max_rel.max()
         .unstack().reindex(columns=["estimates", "standard errors", "log-likelihood"]))
    labels = {"lmm_slope": "random slope (lme4)", "lmm_car1": "CAR(1) residuals (nlme)",
              "lmm_ar1": "AR(1) residuals (nlme)", "gls_hetero": "log-variance model, one person (nlme)",
              "lmm_hetero": "log-variance + random intercept (nlme)", "var1": "person VAR(1) (vars)",
              "mlvar": "multilevel VAR(1) (lme4)", "gtheory": "G-theory components (lme4)",
              "icc": "ICC(2,1) (psych)"}
    fig, ax = style.figure(1, 1, height=3.2)
    y = np.arange(len(g))[::-1]
    for (col, mk), off in zip([("estimates", "o"), ("standard errors", "s"), ("log-likelihood", "D")],
                              (0.18, 0.0, -0.18)):
        x = g[col].to_numpy(float)
        ok = np.isfinite(x)
        ax.scatter(np.clip(x[ok], 1e-16, None), y[ok] + off, s=16, marker=mk, label=col, zorder=3,
                   color=style.SERIES[["estimates", "standard errors", "log-likelihood"].index(col)])
    ax.axvline(REL_TOL, color=style.INK_MUTED, lw=0.8, ls="--")
    ax.text(REL_TOL * 1.3, y[-1] - 0.45, "tolerance", fontsize=6, color=style.INK_SECONDARY, va="bottom")
    if "lmm_hetero" in g.index and g.loc["lmm_hetero", "standard errors"] > REL_TOL:
        yy = y[list(g.index).index("lmm_hetero")]
        ax.annotate("SE definition differs\n(observed information)", (g.loc["lmm_hetero", "standard errors"], yy),
                    xytext=(-4, 9), textcoords="offset points", ha="right", va="bottom", fontsize=6,
                    color=style.INK_SECONDARY, bbox=dict(fc=style.SURFACE, ec="none", pad=1.0), zorder=4)
    ax.set_xscale("log")
    ax.set_xlim(1e-16, 1e-1)
    ax.set_yticks(y, [labels[c] for c in g.index], fontsize=7)
    ax.set_xlabel("largest relative difference from the R fit (over quantities and data sets)")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, frameon=False, fontsize=7)
    ctx.figure(fig, NAME)

    by_case = s.groupby("case", sort=False).agg(max_rel=("max_rel", "max"), agrees=("agrees", "all"))
    return {"n_replicates": n_rep, "n_quantities": int(len(s)), "all_agree": bool(s.agrees.all()),
            "max_rel_by_case": {c: float(x) for c, x in by_case.max_rel.items()},
            "disagreeing": {f"{c}:{q}": f"{n}/{n_rep}: {e}" for c, q, n, e
                            in zip(s.case, s.quantity, s.n_disagree, s.explanation) if n},
            "py_lower_likelihood": int((v.loglik_py_minus_r < -LL_TOL).sum())}


if __name__ == "__main__":
    C.main(__import__(__name__))
