import warnings

import numpy as np
import pandas as pd
import pytest
from helpers_dynamics import A3, NAMES, simulate_var, study_from_arrays

from precisionwear import Study
from precisionwear.dynamics import DataWarning, daily_table, lagged_design, make_panel


def test_lagged_design_keeps_only_pairs_that_are_one_step_apart():
    V = np.arange(16, dtype=float).reshape(8, 2)
    V[3] = np.nan                       # gap at step 3 removes pairs (2,3) and (3,4)
    Y, X, rows = lagged_design(V, 1)
    assert rows.tolist() == [1, 2, 5, 6, 7]
    np.testing.assert_array_equal(X, V[rows - 1])
    _, X2, rows2 = lagged_design(V, 2)
    assert rows2.tolist() == [2, 6, 7]
    np.testing.assert_array_equal(X2[:, 2:], V[rows2 - 2])


def test_study_with_skipped_sessions_becomes_a_gappy_grid():
    rng = np.random.default_rng(0)
    arrays = {"p1": simulate_var(A3, 20, rng), "p2": simulate_var(A3, 15, rng)}
    study = study_from_arrays(arrays, skip={"p1": [5, 6], "p2": [0]})
    panel = make_panel(study, ["sleep", "stress", "pfc"])
    assert panel.variables == NAMES
    p1, p2 = panel["p1"], panel["p2"]
    assert p1.T == 20 and np.isnan(p1.values[[5, 6]]).all()
    np.testing.assert_allclose(p1.values[7], arrays["p1"][7])
    assert p1.n_pairs(1) == 19 - 3      # pairs (4,5), (5,6), (6,7) are gone
    assert p2.T == 14 and p2.origin == 2   # first recorded session is order 2
    s = panel.summary()
    assert s.set_index("subject").loc["p1", "lag1_pairs"] == 16


def test_time_by_day_uses_calendar_gaps():
    rng = np.random.default_rng(1)
    study = study_from_arrays({"p1": simulate_var(A3, 10, rng)}, skip={"p1": [3]})
    panel = make_panel(study, NAMES, time="day")
    assert panel["p1"].T == 10 and np.isnan(panel["p1"].values[3]).all()
    assert panel.time_unit == "day"


def test_short_gaps_interpolated_long_gaps_left_alone():
    df = pd.DataFrame({"subject": "a", "order": np.arange(10),
                       "x": [0, 1, np.nan, 3, np.nan, np.nan, np.nan, 7, 8, 9.0]})
    v = make_panel(df, ["x"], interpolate_max=1)["a"].values[:, 0]
    assert v[2] == pytest.approx(2.0)
    assert np.isnan(v[4:7]).all()


def test_standardise_and_detrend_within_person():
    t = np.arange(40.0)
    rng = np.random.default_rng(2)
    df = pd.DataFrame({"subject": "a", "order": t, "x": 5 + 0.5 * t + rng.standard_normal(40),
                       "y": 100 + 10 * rng.standard_normal(40)})
    s = make_panel(df, ["x", "y"], standardise=True, detrend=True)["a"]
    np.testing.assert_allclose(np.nanmean(s.values, 0), 0, atol=1e-12)
    np.testing.assert_allclose(np.nanstd(s.values, 0, ddof=1), 1)
    assert abs(np.polyfit(t, s.values[:, 0], 1)[0]) < 1e-10
    assert s.means[1] == pytest.approx(df.y.mean())       # raw means survive


def test_constant_person_is_dropped_with_warning():
    df = pd.DataFrame({"subject": ["a"] * 5 + ["b"] * 5, "order": list(range(5)) * 2,
                       "x": [1, 2, 3, 2, 1, 4, 4, 4, 4, 4.0]})
    with pytest.warns(DataWarning, match="constant"):
        panel = make_panel(df, ["x"], standardise=True)
    assert panel.subjects == ["a"]


def test_duplicate_steps_are_averaged_with_warning():
    df = pd.DataFrame({"subject": "a", "order": [0, 1, 1, 2], "x": [0, 1, 3, 4.0]})
    with pytest.warns(DataWarning, match="averaged"):
        v = make_panel(df, ["x"])["a"].values[:, 0]
    assert v.tolist() == [0, 2, 4]


def test_daily_table_aggregates_streams_and_joins_sessions():
    ts = pd.date_range("2026-03-01 06:00", periods=4 * 24, freq="h")
    streams = pd.DataFrame({"subject": "a", "timestamp": ts, "modality": "wristband", "measure": "hr",
                            "value": np.repeat([60.0, 70, 80, 90], 24)})
    streams = streams[~((ts >= "2026-03-03 06:00") & (ts < "2026-03-04 03:00"))]   # sparse day
    sessions = pd.DataFrame({"subject": "a", "session": ["s1", "s2"],
                             "start": pd.to_datetime(["2026-03-01 10:00", "2026-03-04 10:00"])})
    feats = pd.DataFrame({"subject": "a", "session": ["s1", "s2"], "modality": "fnirs",
                          "measure": "beta", "value": [1.0, 2.0]})
    study = Study(sessions=sessions, streams=streams, features=feats)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        d = daily_table(study, min_count=6, day_start_hour=6)
    d = d.set_index("day")
    assert d.loc["2026-03-01", "wristband:hr"] == 60
    assert np.isnan(d.loc["2026-03-03", "wristband:hr"])      # 3 samples < min_count
    assert d.loc["2026-03-04", "fnirs:beta"] == 2.0
    panel = make_panel(d.reset_index(), ["hr", "beta"], time="day", min_pairs=0)
    assert panel["a"].T == 4
