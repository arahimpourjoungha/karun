import numpy as np
import pytest

from helpers_longitudinal import feature_study
from precisionwear.coupling import lagged_coupling, phase_moderation
from precisionwear.design import DesignError


def _lead_study(rng, n_subj=4, n_sess=40, lead=2, drop=None):
    """mood(t + lead) = 0.8 sleep(t) + noise, generated on the full session grid before any drop."""
    x = rng.normal(size=(n_subj, n_sess))
    y = rng.normal(0, 0.5, (n_subj, n_sess))
    y[:, lead:] += 0.8 * x[:, :n_sess - lead]
    return feature_study({"wristband:sleep": x, "ema:mood": y}, drop=drop)


def test_lag_profile_peaks_at_the_planted_lead():
    out = lagged_coupling(_lead_study(np.random.default_rng(0)), "sleep", "mood", max_lag=3).set_index("lag")
    assert out["r"].idxmax() == 2
    assert out.loc[2, "r"] > 0.7 and out.loc[2, "q"] < 1e-6
    assert (out.drop(index=2)["r"].abs() < 0.2).all()


def test_gaps_are_respected():
    drop = {"s01": [10, 20]}
    out = lagged_coupling(_lead_study(np.random.default_rng(1), drop=drop), "sleep", "mood",
                          max_lag=2).set_index("lag")
    # s01 loses t in {8, 10, 18, 20} at lag 2; the others keep all 38 pairs
    assert out.loc[2, "n_pairs"] == 34 + 3 * 38
    assert out.loc[0, "n_pairs"] == 38 + 3 * 40
    assert out.loc[2, "r"] > 0.7                       # a naive shift would have mixed lags 2 and 3 at the gaps


def test_calendar_day_lags_match_session_lags_for_daily_sessions():
    st = _lead_study(np.random.default_rng(2), drop={"s02": [5]})
    a = lagged_coupling(st, "sleep", "mood", max_lag=2)
    b = lagged_coupling(st, "sleep", "mood", max_lag=2, time="start")
    assert np.allclose(a["r"], b["r"]) and (a["n_pairs"] == b["n_pairs"]).all()


def test_lagged_coupling_needs_order():
    rng = np.random.default_rng(3)
    st = feature_study({"x": rng.normal(size=(2, 4)), "y": rng.normal(size=(2, 4))})
    with pytest.raises(DesignError, match="lagged_coupling"):
        lagged_coupling(st, "x", "y")


def _phase_study(rng, n_subj=6, n_sess=30, slope_off=0.0, slope_on=0.6):
    phases = ["off"] * (n_sess // 2) + ["on"] * (n_sess - n_sess // 2)
    on = np.array([p == "on" for p in phases])
    x = rng.normal(size=(n_subj, n_sess)) + 1.5 * on                 # phase shifts the level of x ...
    dev = x - np.where(on, x[:, on].mean(1, keepdims=True), x[:, ~on].mean(1, keepdims=True))
    y = (np.where(on, slope_on, slope_off) * dev + 2.0 * on          # ... and of y
         + rng.normal(0, 1, (n_subj, 1)) + rng.normal(0, 0.5, (n_subj, n_sess)))
    return feature_study({"fnirs:dlpfc": y, "ema:craving": x}, phases=phases)


def test_recovers_phase_dependent_coupling():
    res = phase_moderation(_phase_study(np.random.default_rng(4)), "craving", "dlpfc")
    assert res.phases == ("off", "on")
    r = res.correlations.set_index("phase")["r"]
    assert abs(r["off"]) < 0.2 and r["on"] > 0.6
    assert res.z < 0 and res.p_fisher < 1e-6
    i = res.interaction
    assert abs(i["estimate"] - 0.6) < 3 * i["se"] and i["p"] < 1e-6
    assert res.slopes["off"] == pytest.approx(0.0, abs=0.2) and res.slopes["on"] == pytest.approx(0.6, abs=0.2)


def test_phase_tests_are_calibrated_when_coupling_is_equal():
    rng = np.random.default_rng(5)
    fisher, inter = [], []
    for _ in range(150):
        res = phase_moderation(_phase_study(rng, n_subj=4, n_sess=20, slope_off=0.4, slope_on=0.4),
                               "craving", "dlpfc")
        fisher.append(res.p_fisher < 0.05)
        inter.append(res.interaction["p"] < 0.05)
    assert 0.01 <= np.mean(fisher) <= 0.10              # binomial SD 0.018 around 0.05
    assert 0.01 <= np.mean(inter) <= 0.10


def test_phase_moderation_needs_two_phases():
    rng = np.random.default_rng(6)
    st = feature_study({"x": rng.normal(size=(2, 12)), "y": rng.normal(size=(2, 12))})
    with pytest.raises(DesignError, match="two phases"):
        phase_moderation(st, "x", "y")
    st3 = feature_study({"x": rng.normal(size=(2, 12)), "y": rng.normal(size=(2, 12))},
                        phases=["a"] * 4 + ["b"] * 4 + ["c"] * 4)
    with pytest.raises(ValueError, match="Choose two phases"):
        phase_moderation(st3, "x", "y")
    assert phase_moderation(st3, "x", "y", phases=("a", "c")).phases == ("a", "c")
