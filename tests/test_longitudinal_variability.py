import numpy as np
import pytest

from helpers_longitudinal import feature_study, two_level
from precisionwear.design import DesignError
from precisionwear.longitudinal import ORDER_BEARING, ORDER_FREE, SessionGapWarning, iv_metrics, state_trait


def test_order_free_metrics_ignore_order_and_order_bearing_ones_do_not():
    rng = np.random.default_rng(0)
    drift = np.linspace(-2, 2, 20) + rng.normal(0, 0.1, 20)    # slow drift
    shuffled = rng.permutation(drift)                          # the same values, no succession
    st = feature_study({"hr": np.vstack([drift, shuffled])}, modality="wristband")
    m = iv_metrics(st, "hr").set_index("subject")
    a, b = m.loc["s01"], m.loc["s02"]
    for c in ORDER_FREE:
        assert a[c] == pytest.approx(b[c])
    assert a["mssd"] < 0.2 * b["mssd"]
    assert a["ar1"] > 0.8 and abs(b["ar1"]) < 0.5
    assert a["rmssd_isd_ratio"] < 0.4 and b["rmssd_isd_ratio"] > 1.0  # ~sqrt(2) when unrelated
    assert list(m.attrs["order_bearing"]) == ORDER_BEARING


def test_white_noise_ratio_near_sqrt2():
    rng = np.random.default_rng(1)
    st = feature_study({"mood": rng.normal(size=(30, 40))})
    m = iv_metrics(st, "mood")
    assert m["rmssd_isd_ratio"].mean() == pytest.approx(np.sqrt(2), abs=0.06)
    assert m["ar1"].mean() == pytest.approx(-1 / 40, abs=0.07)       # small-sample bias of r1 is about -1/n


def test_gaps_are_reported():
    rng = np.random.default_rng(2)
    st = feature_study({"mood": rng.normal(size=(2, 10))}, drop={"s01": [4, 7]})
    with pytest.warns(SessionGapWarning, match="s01"):
        m = iv_metrics(st, "mood")
    assert m.set_index("subject")["n_gaps"].to_dict() == {"s01": 2, "s02": 0}


def test_iv_needs_three_ordered_sessions():
    rng = np.random.default_rng(3)
    with pytest.raises(DesignError):
        iv_metrics(feature_study({"mood": rng.normal(size=(1, 2))}), "mood")


def test_state_trait_recovers_planted_split():
    rng = np.random.default_rng(4)
    trait = two_level(rng, 30, 15, sd_between=2.0, sd_within=1.0, mean=5)   # icc 0.8
    state = two_level(rng, 30, 15, sd_between=0.5, sd_within=2.0)           # icc 0.06
    st = feature_study({"trait_like": trait, "state_like": state})
    bm = state_trait(st, ["trait_like", "state_like"]).by_measure.set_index("element")
    t, s = bm.loc["ema:trait_like"], bm.loc["ema:state_like"]
    assert t["icc"] == pytest.approx(0.8, abs=0.08)
    assert t["sd_within"] == pytest.approx(1.0, rel=0.08)
    assert t["sd_between"] == pytest.approx(2.0, rel=0.3)
    assert s["pct_within"] > 85 and t["pct_within"] < 30
    assert t["mean"] == pytest.approx(5, abs=0.9)


def test_state_trait_by_subject_separates_drift_from_state():
    rng = np.random.default_rng(5)
    drift = np.linspace(0, 4, 16)[None, :] + rng.normal(0, 0.3, (3, 16))
    st = feature_study({"focus": drift})
    by = state_trait(st, "focus").by_subject
    assert (by["pct_trend"] > 90).all() and (by["pct_state"] < 10).all()


def test_state_trait_refuses_one_person():
    rng = np.random.default_rng(6)
    with pytest.raises(DesignError, match="state_trait"):
        state_trait(feature_study({"mood": rng.normal(size=(1, 20))}), "mood")
