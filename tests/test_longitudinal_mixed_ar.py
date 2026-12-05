"""Mixed models with AR(1)/CAR(1) residuals: likelihood, recovery, fit_named and the public analyses."""
import numpy as np
import pandas as pd
import pytest
from helpers_intervention import make_study
from helpers_longitudinal import feature_study
from wnirs.analysis import fit_mixed
from wnirs.analysis.mixed import random_intercept

from precisionwear.coupling import coupling, phase_moderation
from precisionwear.intervention import multilevel_phase_effect, order_adjusted_effects
from precisionwear.longitudinal import fit_mixed_ar, fit_named, growth_curve, lr_test
from precisionwear.longitudinal.mixed_ar import correlation, lag_matrix


def car1_noise(rng, times, rho):
    """Stationary unit-variance CAR(1) noise at ``times``: corr = rho^|dt|."""
    e = np.empty(times.size)
    e[0] = rng.normal()
    for j in range(1, times.size):
        a = rho ** (times[j] - times[j - 1])
        e[j] = a * e[j - 1] + np.sqrt(1 - a * a) * rng.normal()
    return e


def panel(rng, G=12, k=25, rho=0.6, beta=(1.0, 0.5), sd_u=1.0, gaps=True):
    """G people, k sessions each at irregular integer times, y = b0 + b1 x + u + CAR(1) noise."""
    rows = []
    for i in range(G):
        t = np.cumsum(rng.integers(1, 4, k) if gaps else np.ones(k, int)).astype(float)
        x = rng.normal(size=k)
        y = beta[0] + beta[1] * x + sd_u * rng.normal() + car1_noise(rng, t, rho)
        rows.append(pd.DataFrame(dict(subject=f"s{i}", t=t, x=x, y=y)))
    return pd.concat(rows, ignore_index=True)


def test_iid_matches_wnirs_random_intercept():
    rng = np.random.default_rng(0)
    d = panel(rng, rho=0.0)
    X = np.column_stack([np.ones(len(d)), d["x"]])
    a = fit_mixed(d["y"].to_numpy(), X, [random_intercept("s", d["subject"])])
    b = fit_mixed_ar(d["y"], X, d["subject"], Z=np.ones((len(d), 1)), residual="iid")
    assert b.loglik >= a.loglik - 1e-6
    np.testing.assert_allclose(b.beta, a.beta, atol=1e-4)
    np.testing.assert_allclose(b.se, a.se, rtol=1e-3)


@pytest.mark.parametrize("method", ["reml", "ml"])
def test_loglik_equals_dense_gaussian_likelihood(method):
    rng = np.random.default_rng(1)
    d = panel(rng, G=4, k=8)
    X = np.column_stack([np.ones(len(d)), d["x"]])
    y, Zc = d["y"].to_numpy(), np.ones((len(d), 1))
    f = fit_mixed_ar(y, X, d["subject"], Z=Zc, time=d["t"], residual="car1", method=method)
    V = np.zeros((len(d), len(d)))
    for s in d["subject"].unique():
        i = np.flatnonzero(d["subject"] == s)
        V[np.ix_(i, i)] = f.sigma2 * correlation(lag_matrix(d["t"].to_numpy()[i], "car1"), f.rho, "car1") \
            + f.psi[0, 0]
    Vi = np.linalg.inv(V)
    r = y - X @ f.beta
    ll = -0.5 * (np.linalg.slogdet(V)[1] + r @ Vi @ r + len(y) * np.log(2 * np.pi))
    if method == "reml":
        ll += -0.5 * np.linalg.slogdet(X.T @ Vi @ X)[1] + X.shape[1] / 2 * np.log(2 * np.pi)
    assert f.loglik == pytest.approx(ll, abs=1e-6)
    np.testing.assert_allclose(f.cov_beta, np.linalg.inv(X.T @ Vi @ X), rtol=1e-6)


def test_car1_recovers_rho_and_effects_with_irregular_gaps():
    rng = np.random.default_rng(2)
    d = panel(rng, G=20, k=30, rho=0.6)
    X = np.column_stack([np.ones(len(d)), d["x"]])
    f = fit_mixed_ar(d["y"], X, d["subject"], Z=np.ones((len(d), 1)), time=d["t"], residual="car1")
    assert f.converged
    assert f.rho == pytest.approx(0.6, abs=0.1)
    assert f.beta[1] == pytest.approx(0.5, abs=0.1)
    assert f.psi[0, 0] == pytest.approx(1.0, abs=0.7)


def test_ar1_and_car1_agree_on_consecutive_sessions_and_differ_with_gaps():
    rng = np.random.default_rng(3)
    d = panel(rng, G=6, k=20, rho=0.5, gaps=False)
    X = np.column_stack([np.ones(len(d)), d["x"]])
    kw = dict(Z=np.ones((len(d), 1)), time=d["t"])
    a, c = (fit_mixed_ar(d["y"], X, d["subject"], residual=r, **kw) for r in ("ar1", "car1"))
    assert a.loglik == pytest.approx(c.loglik, abs=1e-5) and a.rho == pytest.approx(c.rho, abs=1e-3)
    g = panel(rng, G=6, k=20, rho=0.5)
    a, c = (fit_mixed_ar(g["y"], X, g["subject"], Z=np.ones((len(g), 1)), time=g["t"], residual=r)
            for r in ("ar1", "car1"))
    assert abs(a.rho - c.rho) > 0.02


def test_lr_test_detects_autocorrelation_and_is_quiet_without():
    rng = np.random.default_rng(4)
    for rho, expect_small in ((0.7, True), (0.0, False)):
        d = panel(rng, G=10, k=25, rho=rho)
        X = np.column_stack([np.ones(len(d)), d["x"]])
        kw = dict(Z=np.ones((len(d), 1)), time=d["t"])
        alt = fit_mixed_ar(d["y"], X, d["subject"], residual="car1", **kw)
        null = fit_mixed_ar(d["y"], X, d["subject"], residual="iid", **kw)
        res = lr_test(alt, null)
        assert res["df"] == 1 and res["statistic"] >= 0
        assert (res["p"] < 0.01) == expect_small


def test_fit_named_car1_keeps_df_rules_and_reports_rho():
    rng = np.random.default_rng(5)
    d = panel(rng, G=10, k=20, rho=0.6)
    d["x_between"] = d.groupby("subject")["x"].transform("mean")
    d["x_within"] = d["x"] - d["x_between"]
    iid = fit_named(d, "y", ["x_within", "x_between"], group="subject", slope="x_within")
    ar = fit_named(d, "y", ["x_within", "x_between"], group="subject", slope="x_within",
                   residual="car1", time="t")
    pd.testing.assert_series_equal(iid.coefficients["df"], ar.coefficients["df"])
    assert ar.residual == "car1" and 0.4 < ar.rho < 0.8 and ar.lrt["p"] < 0.05
    assert iid.residual == "iid" and iid.rho == 0.0 and iid.lrt is None
    assert ar.variance("subject", "x_within") >= 0
    assert ar.aic < ar.lrt["aic_null"]


def test_fit_named_one_group_is_gls():
    rng = np.random.default_rng(6)
    t = np.cumsum(rng.integers(1, 3, 60)).astype(float)
    d = pd.DataFrame(dict(t=t, x=rng.normal(size=60)))
    d["y"] = 0.3 * d["x"] + car1_noise(rng, t, 0.7)
    f = fit_named(d, "y", ["x"], residual="car1", time="t")
    assert f.kind == "gls" and f.coefficients["df"].eq(58).all() and f.rho > 0.4


def test_errors():
    d = pd.DataFrame(dict(subject=["a"] * 3 + ["b"] * 3, y=np.arange(6.0), x=[0, 1, 2, 0, 1, 1.5],
                          t=[1, 2, 2, 1, 2, 3.0]))
    with pytest.raises(ValueError, match="residual must be"):
        fit_named(d, "y", ["x"], group="subject", residual="arma")
    with pytest.raises(ValueError, match="time column"):
        fit_named(d, "y", ["x"], group="subject", residual="car1")
    with pytest.raises(ValueError, match="share a time"):
        fit_named(d, "y", ["x"], group="subject", residual="car1", time="t")


def ar_features(rng, n, k, rho, drop_rate=0.25):
    """x slowly varying (CAR(1) itself), y = 0 * x + person effect + CAR(1) noise; sessions dropped at random."""
    x, y = np.empty((n, k)), np.empty((n, k))
    t = np.arange(1, k + 1, dtype=float)
    for i in range(n):
        x[i] = car1_noise(rng, t, rho)
        y[i] = rng.normal() + car1_noise(rng, t, rho)
    drop = {f"s{i + 1:02d}": list(np.flatnonzero(rng.random(k) < drop_rate) + 1) for i in range(n)}
    return x, y, drop


def test_public_analyses_accept_residual():
    rng = np.random.default_rng(7)
    x, y, drop = ar_features(rng, 8, 20, 0.7)
    st = feature_study({"ema:x": x, "fnirs:y": y}, drop=drop, phases=["baseline"] * 10 + ["treatment"] * 10)
    c = coupling(st, "fnirs:y", "ema:x", residual="car1").table.iloc[0]
    assert c["residual"] == "car1" and c["rho"] > 0.3 and np.isfinite(c["p_lrt_residual"])
    assert coupling(st, "fnirs:y", "ema:x").table.iloc[0]["residual"] == "iid"
    pm = phase_moderation(st, "ema:x", "fnirs:y", residual="car1", time="start")
    assert pm.residual == "car1" and pm.rho > 0.3 and pm.lrt is not None
    gc = growth_curve(st, "fnirs:y", residual="car1").table.iloc[0]
    assert gc["residual"] == "car1" and gc["rho"] > 0.3


def test_intervention_models_accept_residual():
    st = make_study(n_subjects=4, n_sessions=16, switch=[5, 7, 9, 11], n_features=2, effect=0.5, rng=8)
    ml = multilevel_phase_effect(st, time_model="linear", residual="car1")
    assert (ml["residual"] == "car1").all() and ml["engine"].eq("precisionwear").all()
    assert multilevel_phase_effect(st, time_model="linear")["rho"].eq(0).all()
    oa = order_adjusted_effects(st, residual="ar1")
    assert (oa["residual"] == "ar1").all() and oa["df"].eq(13).all()
