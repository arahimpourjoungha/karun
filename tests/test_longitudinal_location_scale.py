"""Location-scale models: exact special cases, the marginal likelihood, planted recovery and the design gate."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats

from helpers_longitudinal import feature_study
from precisionwear.design import DesignError, DesignOverrideWarning, check
from precisionwear.longitudinal import fit_heteroscedastic, fit_mels, location_scale
from precisionwear.longitudinal.location_scale import _MELS, _Panel, chi_bar_square_p, scale_lr_test


def mels_data(G: int, S: int, seed: int, *, a_t: float = -0.6, b_t: float = 0.5, a_x: float = 0.0,
              s_v: float = 1.0, s_om: float = 0.5, rho: float = 0.4):
    """Planted MELS: y = b_t T + v_i + e, log var e = a_t T + a_x x_i + omega_i; switch at S // 2."""
    rng = np.random.default_rng(seed)
    C = np.array([[s_om ** 2, rho * s_om * s_v], [rho * s_om * s_v, s_v ** 2]])
    re = rng.multivariate_normal([0, 0], C, G)
    x = rng.normal(size=G)
    T = (np.arange(S) >= S // 2).astype(float)
    lv = a_t * T[None] + a_x * x[:, None] + re[:, :1]
    Y = b_t * T[None] + re[:, 1:] + rng.normal(size=(G, S)) * np.exp(lv / 2)
    d = pd.DataFrame({"subject": np.repeat([f"s{i + 1:02d}" for i in range(G)], S), "treated": np.tile(T, G),
                      "trait": np.repeat(x, S), "value": Y.ravel()})
    return d, re, x, Y


def test_reml_and_ml_reduce_to_least_squares_without_scale_terms():
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"x": rng.normal(size=40)})
    d["y"] = 1 + 0.5 * d["x"] + rng.normal(size=40)
    X = np.column_stack([np.ones(40), d["x"]])
    rss = float(np.sum((d["y"] - X @ np.linalg.lstsq(X, d["y"], rcond=None)[0]) ** 2))
    for method, denom in (("reml", 38), ("ml", 40)):
        f = fit_heteroscedastic(d, "y", ["x"], method=method)
        assert f.coef("scale", "intercept")["estimate"] == pytest.approx(np.log(rss / denom), abs=1e-5)
    f = fit_heteroscedastic(d, "y", ["x"])
    ols = stats.linregress(d["x"], d["y"])
    assert f.coef("mean", "x")["estimate"] == pytest.approx(ols.slope, rel=1e-6)
    assert f.coef("mean", "x")["se"] == pytest.approx(ols.stderr, rel=1e-3)
    with pytest.raises(KeyError):
        f.coef("scale", "x")


def test_heteroscedastic_recovers_a_planted_variance_effect():
    rng = np.random.default_rng(1)
    n = 600
    T = (np.arange(n) >= n // 2).astype(float)
    d = pd.DataFrame({"treated": T, "y": 0.3 * T + rng.normal(size=n) * np.exp((0.2 - 0.8 * T) / 2)})
    f = fit_heteroscedastic(d, "y", ["treated"], ["treated"])
    a = f.coef("scale", "treated")
    assert abs(a["estimate"] + 0.8) < 3 * a["se"] and a["p"] < 1e-6
    assert a["df"] == n - 4
    reduced = fit_heteroscedastic(d, "y", ["treated"])
    lr = scale_lr_test(f, reduced)
    assert lr["df"] == 1 and lr["p"] < 1e-6


def test_mels_marginal_likelihood_matches_direct_integration():
    """The Woodbury + adaptive quadrature likelihood equals a brute-force 2-D integral over (v, omega)."""
    d, *_ = mels_data(2, 4, 3)
    X = np.column_stack([np.ones(8), d["treated"]])
    panel = _Panel(d["value"].to_numpy(), X, X.copy(), np.ones((8, 1)), d["subject"].to_numpy())
    model = _MELS(panel, True, 21)
    s_om, s_v, rho = 0.6, 0.9, 0.3
    L = np.linalg.cholesky(np.array([[s_om ** 2, rho * s_om * s_v], [rho * s_om * s_v, s_v ** 2]]))
    theta = np.array([0.1, 0.4, -0.2, -0.5, np.log(L[0, 0]), L[1, 0], np.log(L[1, 1])])
    got = model.person_loglik(theta)
    C = L @ L.T
    v, om = np.meshgrid(np.linspace(-7, 7, 1401), np.linspace(-4, 4, 801), indexing="ij")
    prior = stats.multivariate_normal(cov=C).pdf(np.stack([om, v], -1))
    for i, (_, g) in enumerate(d.groupby("subject", sort=True)):
        like = prior.copy()
        for y, t in zip(g["value"], g["treated"]):
            like *= stats.norm.pdf(y, 0.1 + 0.4 * t + v, np.exp((-0.2 - 0.5 * t + om) / 2))
        val = integrate.trapezoid(integrate.trapezoid(like, om[0], axis=1), v[:, 0])
        assert got[i] == pytest.approx(np.log(val), abs=1e-4)


def test_mels_recovers_planted_location_and_scale():
    d, re, x, Y = mels_data(40, 30, 4, a_x=0.4)
    f = fit_mels(d, "value", ["treated"], ["treated", "trait"], group="subject")
    assert f.converged
    for sub, term, true in (("mean", "treated", 0.5), ("scale", "treated", -0.6), ("scale", "trait", 0.4)):
        c = f.coef(sub, term)
        assert abs(c["estimate"] - true) < 3 * c["se"], (sub, term, c)
    assert f.coef("scale", "trait")["df"] == 40 - 2           # between-person term: G - p_between
    assert f.coef("scale", "treated")["df"] == 40 * 30 - 40 - 1
    r = f.random.set_index("parameter")
    assert r.loc["sd(omega)", "lo"] < 0.5 < r.loc["sd(omega)", "hi"]
    assert r.loc["corr(omega,intercept)", "lo"] < 0.4 < r.loc["corr(omega,intercept)", "hi"]
    assert np.corrcoef(f.persons["omega"], re[:, 0])[0, 1] > 0.7
    assert np.corrcoef(f.persons["location"], re[:, 1])[0, 1] > 0.9
    assert (f.persons["omega_sd"] > 0).all()
    test = f.random_scale_test()
    assert test["p"] < 1e-3


def test_laplace_is_close_to_quadrature_and_slope_model_runs():
    d, *_ = mels_data(12, 20, 5)
    d["time"] = np.tile(np.arange(20.0), 12)
    d["value"] += np.repeat(np.random.default_rng(55).normal(0, 0.05, 12), 20) * d["time"]
    a = fit_mels(d, "value", ["treated"], ["treated"], group="subject")
    b = fit_mels(d, "value", ["treated"], ["treated"], group="subject", n_quad=1)
    assert b.coef("scale", "treated")["estimate"] == pytest.approx(a.coef("scale", "treated")["estimate"], abs=0.05)
    s = fit_mels(d, "value", ["treated", "time"], ["treated"], group="subject", slope="time")
    assert "sd(time)" in set(s.random["parameter"]) and "slope" in s.persons
    assert s.coef("mean", "time")["df"] == 11
    assert any("fewer than 20 people" in n for n in s.notes)
    with pytest.raises(ValueError):
        fit_mels(d, "value", ["treated"], group="subject", slope="time")


def test_chi_bar_square():
    assert chi_bar_square_p(0.0, 1) == pytest.approx(1.0)
    assert chi_bar_square_p(2.71, 1) == pytest.approx(0.05, abs=0.001)
    assert chi_bar_square_p(5.14, 2) == pytest.approx(0.5 * stats.chi2.sf(5.14, 1) + 0.5 * stats.chi2.sf(5.14, 2))


def study_from(Y: np.ndarray, **kw):
    S = Y.shape[1]
    phases = ["baseline"] * (S // 2) + ["treatment"] * (S - S // 2)
    return feature_study({"ema:mood": Y}, phases=phases, **kw)


def test_study_wrapper_fits_mels_when_the_design_allows():
    d, re, x, Y = mels_data(10, 24, 6)
    st = study_from(Y)
    assert check(st, "location_scale_random_scale")
    res = location_scale(st, "mood")
    assert res.kind == "mels" and res.fit is not None
    assert set(res.coefficients["submodel"]) == {"mean", "scale"}
    assert len(res.persons) == 10 and "p" in res.random_scale_test
    assert set(res.per_person["subject"]) == set(res.persons["subject"])
    assert set(res.two_stage["term"]) == {"intercept", "treated"}


def test_study_wrapper_falls_back_to_per_person_below_the_minimum():
    d, re, x, Y = mels_data(4, 24, 7)
    st = study_from(Y)
    res = location_scale(st, "mood")
    assert res.kind == "per_person" and "no random scale" in res.note
    assert (res.two_stage["df"] == 3).all() and len(res.persons) == 4
    with pytest.raises(DesignError):
        location_scale(st, "mood", random_scale=True)
    with pytest.warns(DesignOverrideWarning):
        forced = location_scale(st, "mood", random_scale=True, override=True, test_random_scale=False)
    assert forced.kind == "mels"


def test_study_wrapper_one_person_and_traits():
    d, re, x, Y = mels_data(1, 30, 8)
    one = location_scale(study_from(Y), "mood")
    assert one.kind == "per_person" and "subject" not in one.coefficients
    assert set(one.coefficients["submodel"]) == {"mean", "scale"}
    d, re, x, Y = mels_data(9, 20, 9, a_x=0.5)
    st = study_from(Y)
    st.participants["trait"] = x
    res = location_scale(st, "mood", mean=["treated", "time"], scale=["treated", "trait"], test_random_scale=False)
    assert "trait" in set(res.coefficients.query("submodel == 'scale'")["term"])
    assert "time" in set(res.coefficients.query("submodel == 'mean'")["term"])
    small = study_from(Y[:3])
    small.participants["trait"] = x[:3]
    res = location_scale(small, "mood", scale=["treated", "trait"])
    assert res.kind == "per_person" and "['trait'] need the MELS" in res.note


def test_too_few_sessions_is_refused():
    d, re, x, Y = mels_data(3, 6, 10)
    with pytest.raises(DesignError):
        location_scale(study_from(Y), "mood")
