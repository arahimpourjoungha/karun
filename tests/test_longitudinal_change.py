import numpy as np
import pandas as pd
import pytest

from helpers_longitudinal import MAP_KEY, feature_study, map_study
from karun import Study
from karun.design import DesignError
from karun.longitudinal import change_detection
from karun.longitudinal.change import bic_models


def test_false_positive_rate_is_nominal_on_noise():
    st = map_study(np.random.default_rng(0), 1, 20, 400, var_e=1.0)
    out = change_detection(st, MAP_KEY, n_perm=199, rng=1)
    fpr = (out["p_change"] < 0.05).mean()
    assert 0.025 <= fpr <= 0.08                                # binomial SD 0.011 around 0.05
    assert 0.15 <= (out["p_change"] < 0.2).mean() <= 0.25
    # BIC on its own picks a change model on noise far more often than 5%
    assert (out["model_bic"] != "constant").mean() > 0.15
    assert out["detected"].mean() < 0.02                       # BH across the 400 elements


def _series_study(y, drop=None):
    return feature_study({"pain": np.atleast_2d(y)}, drop=drop)


def test_recovers_planted_drift():
    rng = np.random.default_rng(2)
    y = 0.15 * np.arange(1, 21) + rng.normal(0, 0.4, 20)
    r = change_detection(_series_study(y), "pain", n_perm=499, rng=0).iloc[0]
    assert r["detected"] and r["model"] == "trend"
    assert r["slope"] == pytest.approx(0.15, abs=0.04)


def test_recovers_planted_step():
    # a 1.5-unit step in 0.4 noise: occasionally a straight line fits nearly as well, and a 3-SD noise
    # value next to the step can move it by one session
    hits, sizes, models = [], [], []
    for seed in range(10):
        rng = np.random.default_rng(seed)
        y = np.r_[np.zeros(10), np.full(10, 1.5)] + rng.normal(0, 0.4, 20)
        r = change_detection(_series_study(y), "pain", n_perm=299, rng=0).iloc[0]
        assert r["detected"]
        models.append(r["model"])
        hits.append(abs(int(r["step_after"]) - 10))
        sizes.append(r["step_size"])
    assert models.count("step") >= 8
    assert max(hits) <= 1 and hits.count(0) >= 6
    assert np.mean(sizes) == pytest.approx(1.5, abs=0.15)


def test_flat_series_is_constant():
    rng = np.random.default_rng(4)
    r = change_detection(_series_study(rng.normal(0, 1, 20)), "pain", n_perm=499, rng=0).iloc[0]
    assert not r["detected"] and r["model"] == "constant"


def test_drift_slope_respects_session_gaps():
    rng = np.random.default_rng(5)
    t = np.arange(1, 25)
    y = 0.2 * t + rng.normal(0, 0.2, 24)
    drop = {"s01": list(range(5, 13))}                         # an 8-session hole
    r = change_detection(_series_study(y, drop=drop), "pain", n_perm=199, rng=0).iloc[0]
    assert r["n_sessions"] == 16 and r["slope"] == pytest.approx(0.2, abs=0.03)


def test_bic_models_matches_direct_fits():
    rng = np.random.default_rng(6)
    y = rng.normal(size=12)
    t = np.arange(12.0)
    b = bic_models(y[None], t, 3)[0]
    n = 12
    ss_t = np.sum((y - np.polyval(np.polyfit(t, y, 1), t)) ** 2)
    best = min(np.sum((y[:m] - y[:m].mean()) ** 2) + np.sum((y[m:] - y[m:].mean()) ** 2) for m in range(3, 10))
    assert b[1] == pytest.approx(n * np.log(ss_t / n) + 2 * np.log(n))
    assert b[2] == pytest.approx(n * np.log(best / n) + 3 * np.log(n))


def test_refusals():
    rng = np.random.default_rng(7)
    with pytest.raises(DesignError, match="at least 8 sessions"):
        change_detection(_series_study(rng.normal(size=6)), "pain")
    # text session labels and no start times: no order, so no change detection
    f = pd.DataFrame({"subject": "a", "session": list("abcdefghij"), "modality": "ema", "measure": "pain",
                      "value": rng.normal(size=10)})
    with pytest.raises(DesignError, match="time order"):
        change_detection(Study(features=f), "pain")


def _ar1_rows(rng, n_subjects, n_sessions, rho):
    from karun.longitudinal.change import ar1_series
    return ar1_series(rho, n_sessions, n_subjects, rng)


def test_ar1_null_is_calibrated_under_serial_correlation_where_the_shuffle_is_not():
    rng = np.random.default_rng(11)
    st = _series_study(_ar1_rows(rng, 150, 16, 0.6))
    ar1 = change_detection(st, "pain", n_perm=199, rng=1)
    shuffle = change_detection(st, "pain", n_perm=199, null="shuffle", rng=1)
    assert ar1["rho"].nunique() == 1 and 0.4 <= ar1["rho"].iloc[0] <= 0.8   # one pooled coefficient
    assert (ar1["p_change"] < 0.05).mean() <= 0.14     # one study: the pooled rho varies between studies
    assert (shuffle["p_change"] < 0.05).mean() >= 0.2
    assert shuffle["rho"].isna().all()


def test_ar1_null_keeps_power_without_serial_correlation():
    rng = np.random.default_rng(12)
    Y = rng.normal(0, 1, (60, 20))
    Y[:30, 10:] += 2.0
    out = change_detection(_series_study(Y), "pain", n_perm=199, rng=2)
    stepped = out["subject"].isin(out["subject"].unique()[:30])
    assert (out.loc[stepped, "p_change"] < 0.05).mean() >= 0.7
    assert (out.loc[~stepped, "p_change"] < 0.05).mean() <= 0.15


def test_ar1_null_warns_when_too_few_series_are_pooled():
    rng = np.random.default_rng(13)
    with pytest.warns(UserWarning, match="estimated from 3 series"):
        change_detection(_series_study(rng.normal(size=(3, 12))), "pain", n_perm=49, rng=0)
    with pytest.warns(UserWarning, match="rho_pool='series'"):
        change_detection(_series_study(rng.normal(size=(12, 12))), "pain", n_perm=49, rho_pool="series", rng=0)


def test_unknown_null_or_pool_is_rejected():
    st = _series_study(np.random.default_rng(14).normal(size=(2, 12)))
    with pytest.raises(ValueError, match="null"):
        change_detection(st, "pain", null="block")
    with pytest.raises(ValueError, match="rho_pool"):
        change_detection(st, "pain", rho_pool="channel")


def test_rho_pool_element_estimates_one_coefficient_per_element():
    st = map_study(np.random.default_rng(5), 12, 12, 3, var_e=1.0)
    by_element = change_detection(st, MAP_KEY, n_perm=29, rho_pool="element", rng=0)
    study = change_detection(st, MAP_KEY, n_perm=29, rho_pool="study", rng=0)
    assert study["rho"].nunique() == 1
    assert (by_element.groupby("element")["rho"].nunique() == 1).all()
    assert by_element["rho"].nunique() == 3                      # one per element, pooled over the 12 people
