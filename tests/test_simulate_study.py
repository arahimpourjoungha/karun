"""Simulated studies: schema, reproducibility, design schedules, presets and input checks."""
import time
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from karun import Study
from karun.core import FEATURE_COLUMNS, SESSION_COLUMNS, STREAM_COLUMNS
from karun.simulate import (DesignConfig, EMAConfig, EMAItem, MapEffects, StudyConfig, confounded_config,
                                    demo_config, demo_study, null_config, simulate_study, staggered_config)


@pytest.fixture(scope="module")
def sim():
    return simulate_study(StudyConfig(design=DesignConfig(n_subjects=4, n_sessions=6, n_baseline=3)))


def test_study_schema(sim):
    st = sim.study
    assert isinstance(st, Study)
    assert list(st.sessions.columns[:len(SESSION_COLUMNS)]) == SESSION_COLUMNS
    assert set(STREAM_COLUMNS) <= set(st.streams.columns) and set(FEATURE_COLUMNS) <= set(st.features.columns)
    assert st.subjects == ["1001", "1002", "1003", "1004"]
    assert (st.n_sessions() == 6).all()
    assert len(st.sessions) == 4 * 6 * 3                       # one row per task
    assert set(st.sessions["phase"]) == {"baseline", "treatment"}
    assert set(st.streams["modality"]) == {"wristband", "ema"}
    assert {"HeartRate", "Steps", "SleepMinutes", "SleepEfficiency", "HRV_RMSSD"} <= set(st.streams["measure"])
    assert set(st.features["modality"]) == {"behaviour", "fnirs", "eeg"}
    assert not st.features["value"].isna().any()
    # every session's tasks are ordered in time and share the session's order
    s = st.sessions.sort_values(["subject", "order", "start"])
    assert (s.groupby(["subject", "session"])["order"].nunique() == 1).all()
    assert s.groupby("subject")["start"].apply(lambda t: t.is_monotonic_increasing).all()


def test_maps_shapes(sim):
    maps = sim.study.maps
    assert ("fnirs", "NBack", "hbo_beta/task") in maps and ("fnirs", "Rest", "hbo_z/connectivity") in maps
    assert ("fnirs", "Rest", "hbo_beta/task") not in maps            # rest has no activation contrast
    assert ("eeg", "Rest", "alpha_log_abs") in maps and ("eeg", "Flanker", "coh_z_alpha") in maps
    v = maps[("fnirs", "NBack", "hbo_beta/task")]
    assert len(v) == 24 and v[0].measure.shape == (31,)
    M = maps[("fnirs", "Rest", "hbo_z/connectivity")][0].measure
    assert M.shape == (31, 31) and np.allclose(M, M.T, equal_nan=True) and np.isnan(np.diag(M)).all()
    assert maps[("eeg", "NBack", "theta_log_abs")][0].measure.shape == (8,)
    first = v[0]
    assert first.order == 1.0 and first.datetime is not None and first.task == "NBack"
    # truth keeps the same map before noise
    t = sim.truth.map_truth("fnirs", "NBack", "hbo_beta/task")
    assert t.clean_map(first.subject, first.session).shape == (31,)
    assert np.allclose(t.observed[0, 0], first.measure)


def test_wide_has_one_row_per_session(sim):
    W = sim.study.wide()
    assert len(W) == 24
    assert {"behaviour:accuracy", "fnirs:hbo_beta/task/L_dlPFC", "fnirs:hbo_beta/task/dlPFC",
            "fnirs:hbo_mean_z/connectivity", "eeg:alpha_abs"} <= set(W)


def test_reproducible_by_seed():
    cfg = StudyConfig(design=DesignConfig(n_subjects=3, n_sessions=4, n_baseline=2))
    a, b, c = simulate_study(cfg), simulate_study(cfg), simulate_study(cfg, seed=1)
    pd.testing.assert_frame_equal(a.study.features, b.study.features)
    pd.testing.assert_frame_equal(a.study.streams, b.study.streams)
    key = ("fnirs", "NBack", "hbo_beta/task")
    assert all(np.array_equal(x.measure, y.measure) for x, y in zip(a.study.maps[key], b.study.maps[key]))
    assert not np.allclose(a.study.maps[key][0].measure, c.study.maps[key][0].measure)
    assert c.truth.config.seed == 1 and cfg.seed == 0            # the caller's config is not mutated


def test_components_are_seeded_independently():
    cfg = StudyConfig(design=DesignConfig(n_subjects=3, n_sessions=4, n_baseline=2))
    full = simulate_study(cfg)
    cfg_no_eeg = replace(cfg, brain=replace(cfg.brain, eeg=False))
    part = simulate_study(cfg_no_eeg)
    key = ("fnirs", "Flanker", "hbo_beta/task")
    assert all(np.array_equal(x.measure, y.measure) for x, y in zip(full.study.maps[key], part.study.maps[key]))
    assert not any(k[0] == "eeg" for k in part.study.maps)
    pd.testing.assert_frame_equal(full.study.streams, part.study.streams)


def test_demo_is_fast():
    t0 = time.perf_counter()
    demo_study()
    assert time.perf_counter() - t0 < 10.0


def test_confounded_and_staggered_schedules():
    conf = simulate_study(confounded_config(n_subjects=8, n_sessions=12)).truth.subjects
    stag = simulate_study(staggered_config(n_subjects=8, n_sessions=12)).truth.subjects
    assert conf["switch_session"].nunique() == 1 and conf["switch_session"].iloc[0] == 7
    assert stag["switch_session"].nunique() >= 5
    assert stag["switch_session"].between(3, 9).all()


def test_phase_follows_switch_and_treatment_day():
    sim = simulate_study(demo_config(n_subjects=6, n_sessions=10))
    v, subj = sim.truth.visits, sim.truth.subjects.set_index("subject")
    for s, g in v.groupby("subject"):
        k = subj.loc[s, "switch_session"]
        assert ((g["order"] >= k) == (g["phase"] == "treatment")).all()
        assert subj.loc[s, "treatment_start_day"] == g.loc[g["order"] == k - 1, "day"].iloc[0] + 1
    daily = sim.truth.daily
    first = daily[daily["treated"]].groupby("subject")["day"].min()
    assert (first == subj.loc[first.index, "treatment_start_day"]).all()


def test_untreated_groups_stay_baseline():
    cfg = StudyConfig(design=DesignConfig(n_subjects=6, n_sessions=5, n_baseline=2, treated_groups=("patient",)))
    t = simulate_study(cfg).truth
    ctrl = t.subjects[t.subjects["group"] == "control"]
    assert ctrl["switch_session"].isna().all()
    assert (t.visits[t.visits["subject"].isin(ctrl["subject"])]["phase"] == "baseline").all()


def test_no_intervention_design():
    cfg = StudyConfig(design=DesignConfig(n_subjects=2, n_sessions=4, n_baseline=None))
    sim = simulate_study(cfg)
    assert (sim.study.sessions["phase"] == "baseline").all()
    assert (sim.truth.map_truth("fnirs", "NBack", "hbo_beta/task").subjects["intervention"] == 0).all()


def test_preset_arguments():
    assert null_config(n_subjects=5, seed=3).design.n_subjects == 5
    assert null_config(seed=3).seed == 3
    with pytest.raises(TypeError, match="unknown preset argument"):
        null_config(n_subject=5)


@pytest.mark.parametrize("change, match", [
    (dict(design=DesignConfig(stagger=(1, 4))), "stagger"),
    (dict(design=DesignConfig(n_baseline=16)), "n_baseline"),
    (dict(design=DesignConfig(n_sessions=1)), "two sessions"),
    (dict(ema=EMAConfig(items=(EMAItem("x", "mood", 1.2),))), "loading"),
    (dict(ema=EMAConfig(items=(EMAItem("x", "anger", 0.5),))), "unknown state"),
])
def test_invalid_configs_are_refused(change, match):
    with pytest.raises(ValueError, match=match):
        simulate_study(StudyConfig(**change))


def test_unknown_coupling_state_is_refused():
    cfg = StudyConfig(design=DesignConfig(n_subjects=2, n_sessions=3, n_baseline=1))
    cfg.brain.fnirs_activation = MapEffects(coupling={"anger": 0.3})
    with pytest.raises(ValueError, match="unknown state"):
        simulate_study(cfg)


def test_lag_needs_lead_in():
    cfg = StudyConfig(design=DesignConfig(lead_in_days=1))
    cfg.brain.fnirs_activation = MapEffects(lag_days=3)
    with pytest.raises(ValueError, match="lead-in"):
        simulate_study(cfg)


def test_intraday_variation_is_off_by_default_and_moves_minute_streams():
    from karun.simulate.states import simulate_intraday
    cfg = StudyConfig(design=DesignConfig(n_subjects=3, n_sessions=4, n_baseline=2))
    base = simulate_study(cfg)
    assert "stress_z_now" not in base.truth.visits
    cfg_i = replace(cfg, states=replace(cfg.states, intraday_sd=1.5))
    moved = simulate_study(cfg_i)
    v = moved.truth.visits
    assert {"stress_z_now", "energy_z_now"} <= set(v.columns)
    assert not np.allclose(v["stress_z_now"], v["stress_z"])
    pd.testing.assert_frame_equal(base.truth.daily, moved.truth.daily)       # daily states untouched
    hr = lambda s: s.study.streams.query("measure == 'HeartRate'")["value"].to_numpy()
    assert hr(base).shape == hr(moved).shape and not np.array_equal(hr(base), hr(moved))
    sleep = lambda s: s.study.streams.query("measure == 'SleepMinutes'")["value"].to_numpy()
    assert np.array_equal(sleep(base), sleep(moved))                          # nightly measures follow the day
    z = simulate_intraday(60, 2.0, 90.0, np.eye(2), np.random.default_rng(0)).z[:, 0]
    assert abs(z.std() - 2.0) < 0.3
    assert abs(np.corrcoef(z[:-18], z[18:])[0, 1] - np.exp(-1)) < 0.1        # 90 min = 18 steps of 5 min
