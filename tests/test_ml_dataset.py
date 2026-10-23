"""Daily panel and lagged dataset: right values on the right days, nothing from the target day or later."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from precisionwear.ml import LeakageError, LeakageWarning, audit_leakage, daily_panel, make_dataset
from precisionwear.ml.dataset import _baselines

from helpers_ml import MOOD, ar1_study, simulated


@pytest.fixture(scope="module")
def demo():
    sim = simulated("demo")
    return sim, daily_panel(sim.study).composite("ema:mood", MOOD)


def test_panel_schedule_matches_planted_treatment(demo):
    sim, panel = demo
    m = panel.data.merge(sim.truth.daily[["subject", "date", "treated"]], on=["subject", "date"])
    assert len(m) > 0.95 * len(sim.truth.daily)
    assert (m["design:treated"].astype(bool) == m["treated"]).mean() > 0.99


def test_panel_columns_and_sampling(demo):
    _, panel = demo
    c = panel.columns.set_index("column")
    assert c.loc["ema:happy", "sampling"] == "daily"
    assert c.loc["wristband:HeartRate", "sampling"] == "daily"
    assert (c.loc[c.modality.isin(["fnirs", "eeg", "behaviour"]), "sampling"] == "session").all()
    assert c.loc["design:treated", "sampling"] == "known"
    days = panel.data.groupby("subject")["day"].agg(["min", "max", "size"])
    assert (days["size"] == days["max"] - days["min"] + 1).all()          # contiguous grid
    assert panel.composites["ema:mood"] == ["ema:happy", "ema:sad"]


def test_heart_rate_tracks_planted_stress(demo):
    """The daily HR mean must carry the planted same-day stress coupling (2.5 bpm per SD)."""
    sim, panel = demo
    m = panel.data.merge(sim.truth.daily[["subject", "date", "stress_z"]], on=["subject", "date"]).dropna(
        subset=["wristband:HeartRate"])
    hr = m["wristband:HeartRate"] - m.groupby("subject")["wristband:HeartRate"].transform("mean")
    z = m["stress_z"] - m.groupby("subject")["stress_z"].transform("mean")
    slope = float(np.polyfit(z, hr, 1)[0])
    assert 1.5 < slope < 3.5


def test_lags_hold_the_previous_days_values():
    study = ar1_study(n_subjects=2, n_days=30)
    panel = daily_panel(study)
    ds = make_dataset(panel, "ema:y", lags=2)
    p = panel.data.set_index(["subject", "day"])
    for k in [0, 7, 20]:
        s, d = ds.rows.subject[k], ds.rows.day[k]
        assert ds.y[k] == p.loc[(s, d), "ema:y"]
        assert ds.X.loc[k, "history:ema:y[lag1]"] == p.loc[(s, d - 1), "ema:y"]
        assert ds.X.loc[k, "history:ema:y[lag2]"] == p.loc[(s, d - 2), "ema:y"]
        assert ds.X.loc[k, "ema:x[lag1]"] == p.loc[(s, d - 1), "ema:x"]
        past = p.loc[s].loc[: d - 1, "ema:x"]
        assert ds.X.loc[k, "ema:x[pmean]"] == pytest.approx(past.mean())
        assert ds.X.loc[k, "ema:x[lag1,wp]"] == pytest.approx(past.iloc[-1] - past.mean())


def test_features_are_invariant_to_the_future():
    """Rewriting everything from the target day on must not change that row's predictors or baselines."""
    study = ar1_study(n_subjects=3, n_days=40)
    ds = make_dataset(daily_panel(study), "ema:y", lags=3)
    s = study.streams.copy()
    cut = s.timestamp.min().normalize() + pd.Timedelta(days=25)
    s.loc[s.timestamp >= cut, "value"] = 1e3 * np.random.default_rng(1).standard_normal((s.timestamp >= cut).sum())
    study.streams = s
    ds2 = make_dataset(daily_panel(study), "ema:y", lags=3)
    before = ds.rows.date < cut + pd.Timedelta(days=1)       # target day 25 sees only days <= 24
    pd.testing.assert_frame_equal(ds.X[before.to_numpy()], ds2.X[before.to_numpy()])
    pd.testing.assert_frame_equal(ds.baselines[before.to_numpy()], ds2.baselines[before.to_numpy()])
    assert not np.allclose(ds.y[~before.to_numpy()], ds2.y[~before.to_numpy()])


def test_composite_components_are_not_predictors(demo):
    _, panel = demo
    ds = make_dataset(panel, "ema:mood", lags=1)
    assert not any(f.startswith(("ema:happy", "ema:sad")) for f in ds.X)
    assert "history:ema:mood[lag1]" in ds.X
    assert (ds.info.loc[ds.info.kind != "known", "lag"] >= 1).all()


def test_session_target_uses_last_session_value(demo):
    _, panel = demo
    target = panel.columns.query("modality == 'fnirs'")["column"].iloc[0]
    ds = make_dataset(panel, target, lags=1)
    p = panel.data.set_index(["subject", "day"])[target]
    for k in [0, 5, 30]:
        s, d = ds.rows.subject[k], ds.rows.day[k]
        past = p.loc[s].loc[: d - 1].dropna()
        assert ds.X.loc[k, f"history:{target}[last]"] == past.iloc[-1]
        assert ds.X.loc[k, f"history:{target}[age]"] == d - past.index[-1]
        assert ds.baselines.loc[k, "persistence"] == past.iloc[-1]


def test_baselines_use_only_earlier_values():
    y = np.array([1.0, 2.0, np.nan, 4.0, 3.0, 5.0, 2.0, 6.0, 1.0])
    b = _baselines(y, min_pairs=3)
    assert np.isnan(b[0]).all()
    assert b[3, 0] == 2.0 and b[3, 1] == pytest.approx(1.5)             # persistence skips the missing day
    past = np.array([1.0, 2.0, 4.0, 3.0, 5.0])
    m = past.mean()
    phi = np.clip((past[:-1] - m) @ (past[1:] - m) / ((past[:-1] - m) @ (past[:-1] - m)), -1, 1)
    assert b[6, 2] == pytest.approx(m + phi * (past[-1] - m))
    assert b[3, 2] == pytest.approx(b[3, 1])                            # too few pairs: AR(1) = person mean


def test_lag_zero_is_refused():
    panel = daily_panel(ar1_study(n_subjects=2, n_days=20))
    with pytest.raises(LeakageError):
        make_dataset(panel, "ema:y", lags=[0, 1])
    ds = make_dataset(panel, "ema:y", lags=1)
    with pytest.raises(LeakageError, match="target day"):
        ds.add_feature("ema:y_today[lag0]", ds.y, modality="ema", lag=0)
    ok = ds.add_feature("design:holiday[known]", np.zeros(len(ds)), modality="design", lag=0, kind="known")
    assert "design:holiday[known]" in ok.X


def test_audit_flags_a_disguised_copy_but_not_honest_lags():
    ds = make_dataset(daily_panel(ar1_study(n_subjects=6, n_days=50, coupling=0.8)), "ema:y", lags=2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        clean = audit_leakage(ds)                      # no warning on honest features
    assert not clean.flagged.any()
    noisy = ds.y + 0.2 * np.random.default_rng(0).standard_normal(len(ds))
    leaky = ds.add_feature("wristband:smoothed_hr[lag1]", noisy, modality="wristband", lag=1)
    with pytest.warns(LeakageWarning, match="smoothed_hr"):
        a = audit_leakage(leaky)
    assert a.set_index("feature").loc["wristband:smoothed_hr[lag1]", "flagged"]
