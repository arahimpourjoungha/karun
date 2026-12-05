"""Interrupted time series: recovery of planted level and slope changes, autocorrelation, gating."""
import warnings

import numpy as np
import pandas as pd
import pytest

from helpers_intervention import make_study
from precisionwear import Study
from precisionwear.design import DesignError
from precisionwear.intervention import (TimeConfoundWarning, interrupted_time_series, multilevel_its,
                                        segmented_regression)
from precisionwear.intervention.its import ar1_gls, segment_design


def ar_series(n, rho, rng):
    e = np.empty(n)
    e[0] = rng.standard_normal()
    for k in range(1, n):
        e[k] = rho * e[k - 1] + np.sqrt(1 - rho**2) * rng.standard_normal()
    return e


def test_noise_free_series_recovers_every_term_exactly():
    t = np.arange(20.0)
    d = t >= 8
    y = 2 + 0.1 * (t - 8) + 1.5 * d - 0.3 * (t - 8) * d + 1e-9 * np.random.default_rng(0).standard_normal(20)
    for se in ("ols", "hac", "ar1"):
        r = segmented_regression(y, t, d, se=se)
        assert r["baseline_slope"] == pytest.approx(0.1, abs=1e-6)
        assert r["level_change"] == pytest.approx(1.5, abs=1e-6)
        assert r["slope_change"] == pytest.approx(-0.3, abs=1e-6)
        assert r["post_slope"] == pytest.approx(-0.2, abs=1e-6)


def test_lag_drops_transition_sessions_and_ramp_builds_the_level():
    t = np.arange(12.0)
    d = t >= 6
    X, keep = segment_design(t, d, lag=2)
    assert keep.sum() == 10 and not keep[6] and not keep[7] and keep[8]
    assert X[X[:, 2] > 0, 1].min() == 0                     # time measured from the first post-lag session
    X, _ = segment_design(t, d, ramp=2)
    np.testing.assert_allclose(X[6:9, 2], [1 / 3, 2 / 3, 1])


def test_ar1_rho_is_recovered_on_long_series():
    rng = np.random.default_rng(1)
    t = np.arange(400.0)
    X = np.column_stack([np.ones_like(t), t / 400])
    est = [ar1_gls(1 + ar_series(400, 0.6, rng), X)["rho"] for _ in range(5)]
    assert np.mean(est) == pytest.approx(0.6, abs=0.06)


def test_autocorrelation_inflates_naive_slope_false_positives_and_ar1_corrects():
    rng = np.random.default_rng(2)
    t = np.arange(24.0)
    d = t >= 12
    rej = {"ols": 0, "ar1": 0}
    n = 300
    for _ in range(n):
        y = ar_series(24, 0.6, rng)
        for se in rej:
            rej[se] += segmented_regression(y, t, d, se=se)["slope_change_p"] < 0.05
    assert rej["ols"] / n > 0.12
    assert rej["ar1"] / n < rej["ols"] / n and rej["ar1"] / n < 0.11


def test_study_level_per_person_recovers_a_step():
    st = make_study(n_subjects=3, n_sessions=24, switch=12, n_features=2, effect=[2.0, 0.0], rng=3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", TimeConfoundWarning)
        out = interrupted_time_series(st)
    eff = out[out.measure == "f00"]
    assert (eff["level_change_low"] < 2.0).all() and (eff["level_change_high"] > 2.0).all()
    assert {"level_change_q", "slope_change_q", "rho", "se_method"} <= set(out.columns)
    assert out.attrs["skipped"].empty


def test_series_that_are_not_one_switch_are_skipped_with_a_reason():
    sched = [np.tile([False] * 4 + [True] * 4, 3), np.arange(24) >= 12]
    st = make_study(n_subjects=2, n_sessions=24, schedules=sched, n_features=1, rng=4)
    out = interrupted_time_series(st)
    assert set(out["subject"]) == {"s02"}
    assert "single baseline-to-treatment switch" in out.attrs["skipped"]["reason"].iloc[0]


def test_short_phases_are_refused_by_the_gate():
    st = make_study(n_subjects=1, n_sessions=6, switch=3, n_features=1, rng=5)
    with pytest.raises(DesignError):
        interrupted_time_series(st)


def test_multilevel_its_recovers_average_level_change_and_takes_a_residual_model():
    st = make_study(n_subjects=8, n_sessions=20, switch=list(range(6, 14)), n_features=1, effect=1.0, rng=6)
    out = multilevel_its(st)
    lv = out.set_index("term").loc["level_change"]
    assert lv["low"] < 1.0 < lv["high"] and lv["df"] == 7          # random slope: G - 1 df
    ar = multilevel_its(st, residual="ar1")
    assert set(ar["residual"]) == {"ar1"} and ar.set_index("term").loc["level_change", "estimate"] > 0.5


def test_multilevel_its_warns_when_everyone_switches_together():
    st = make_study(n_subjects=4, n_sessions=16, switch=8, n_features=1, rng=7)
    with pytest.warns(TimeConfoundWarning):
        multilevel_its(st)


def test_its_needs_a_switch_in_the_data():
    s = pd.DataFrame(dict(subject="a", session=[str(i) for i in range(10)], phase="baseline",
                          order=np.arange(10.0) + 1))
    f = pd.DataFrame(dict(subject="a", session=[str(i) for i in range(10)], modality="ema", measure="x",
                          value=np.arange(10.0)))
    with pytest.raises((DesignError, ValueError)):
        interrupted_time_series(Study(sessions=s, features=f))
