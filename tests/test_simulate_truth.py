"""Planted parameters are recoverable from the simulated study by simple, independent checks."""
import warnings
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
import statsmodels.formula.api as smf
from wnirs.analysis import ezddm, gtheory

from precisionwear.simulate import (DesignConfig, StudyConfig, WristbandConfig, confounded_study,
                                    demo_study, null_config, null_study, simulate_study, staggered_study)
from precisionwear.simulate.behaviour import simulate_diffusion

ACT = ("fnirs", "NBack", "hbo_beta/task")


def centred(df: pd.DataFrame, cols: list[str], by: str = "subject") -> pd.DataFrame:
    return df[cols] - df.groupby(by)[cols].transform("mean")


def map_frame(sim, key=ACT) -> pd.DataFrame:
    """One row per subject-session: map mean, responsive-element mean, other-element mean, session truth."""
    t = sim.truth.map_truth(*key)
    obs = np.vstack([m.measure for m in sim.study.maps[key]])
    rows = pd.DataFrame({"subject": [m.subject for m in sim.study.maps[key]],
                         "session": [m.session for m in sim.study.maps[key]],
                         "y": obs.mean(axis=1), "resp": obs[:, t.responsive].mean(axis=1),
                         "other": obs[:, ~t.responsive].mean(axis=1)})
    return rows.merge(sim.truth.visits, on=["subject", "session"])


@pytest.fixture(scope="module")
def default_sim():
    return simulate_study()


@pytest.fixture(scope="module")
def null_sim():
    return null_study()


# ---- states and EMA -------------------------------------------------------------------------------------------

def test_ema_item_loading_is_within_person_correlation(default_sim):
    """The within-person correlation of each item with its latent state recovers the loading.

    Coarsening to 5 or 7 categories attenuates it slightly (by about 4 %), never flips it.
    """
    T = default_sim.truth
    p = T.ema_prompts.merge(T.daily[["subject", "day"] + [f"{k}_z" for k in T.states]], on=["subject", "day"])
    for it in T.ema_items.itertuples():
        d = p[["subject", it.item, f"{it.state}_z"]].dropna()
        c = centred(d, [it.item, f"{it.state}_z"])
        r = np.corrcoef(c[it.item], c[f"{it.state}_z"])[0, 1]
        assert np.sign(r) == np.sign(it.loading)
        assert abs(r - it.loading) < 0.07, (it.item, r, it.loading)
        assert abs(r) <= abs(it.loading) + 0.02


def test_ema_streams_match_complete_prompts(default_sim):
    T, st = default_sim.truth, default_sim.study.streams
    answered = T.ema_prompts[T.ema_prompts["answered"]]
    n_items = int(answered[list(T.ema_items["item"])].notna().sum().sum())
    assert (st["modality"] == "ema").sum() == n_items
    assert 0.75 < T.ema_prompts["answered"].mean() < 0.85             # compliance 0.8


def test_mnar_missingness_depends_on_stress():
    T = demo_study().truth
    p = T.ema_prompts.merge(T.daily[["subject", "day", "stress_z"]], on=["subject", "day"])
    fit = sm.Logit(p["answered"].astype(float), sm.add_constant(p[["stress_z"]])).fit(disp=0)
    assert abs(fit.params["stress_z"] - T.ema["mnar"]) < 0.15
    q = null_study().truth
    p0 = q.ema_prompts.merge(q.daily[["subject", "day", "stress_z"]], on=["subject", "day"])
    fit0 = sm.Logit(p0["answered"].astype(float), sm.add_constant(p0[["stress_z"]])).fit(disp=0)
    assert abs(fit0.params["stress_z"]) < 0.15


def test_var_dynamics_recovered_from_latent_states():
    """Pooled OLS on the daily latent states returns the planted VAR matrices (in z units)."""
    cfg = StudyConfig(design=DesignConfig(n_subjects=12, n_sessions=16, gap_days_mean=12.0))
    cfg.wristband.minute_coverage = "none"
    T = simulate_study(cfg).truth
    cols = [f"{k}_z" for k in T.states]
    est, planted = [], []
    for s, g in T.daily.groupby("subject"):
        Z = g[cols].to_numpy()
        X, Y = Z[:-1] - Z[:-1].mean(0), Z[1:] - Z[1:].mean(0)
        est.append(np.linalg.lstsq(X, Y, rcond=None)[0].T)
        d = T.dynamics[s]
        planted.append(np.diag(1 / d.sd) @ d.A @ np.diag(d.sd))
    assert np.abs(np.mean(est, 0) - np.mean(planted, 0)).max() < 0.08
    assert all(np.abs(np.linalg.eigvals(T.var_matrix(s))).max() < 0.951 for s in T.dynamics)


def test_null_states_have_no_cross_relations(null_sim):
    T = null_sim.truth
    assert all(np.allclose(d.A - np.diag(np.diag(d.A)), 0) for d in T.dynamics.values())
    R = T.daily[[f"{k}_z" for k in T.states]].corr().to_numpy()
    assert np.abs(R - np.eye(len(T.states))).max() < 3.5 / np.sqrt(len(T.daily) / 2)  # AR(1) halves the info


# ---- wristband ------------------------------------------------------------------------------------------------

def _hr_sleep(sim):
    st, T = sim.study.streams, sim.truth
    hr = st[st["measure"] == "HeartRate"].assign(day=lambda d: d["timestamp"].dt.normalize())
    hr = hr.groupby(["subject", "day"])["value"].mean().rename("hr").reset_index()
    daily = T.daily.drop(columns="day").rename(columns={"date": "day"})
    hr = hr.merge(daily, on=["subject", "day"])
    sl = st[st["measure"] == "SleepMinutes"].assign(day=lambda d: d["timestamp"].dt.normalize())
    prev = daily.assign(day=daily["day"] + pd.Timedelta(days=1))
    sl = sl.merge(prev, on=["subject", "day"]).rename(columns={"value": "sleep"})
    return hr, sl


def test_wristband_couplings_and_sleep_lag():
    cfg = StudyConfig(wristband=WristbandConfig(minute_coverage="all", bout_energy=0.0, hr_stress_sd=0.0))
    sim = simulate_study(cfg)
    hr, sl = _hr_sleep(sim)
    c = centred(hr, ["hr", "stress_z"])
    slope = np.polyfit(c["stress_z"], c["hr"], 1)[0]
    assert abs(slope - cfg.wristband.hr_stress) < 0.5
    c = centred(sl, ["sleep", "sleep_need_z", "stress_z"])
    b = np.linalg.lstsq(c[["sleep_need_z", "stress_z"]].to_numpy(), c["sleep"].to_numpy(), rcond=None)[0]
    assert abs(b[0] - cfg.wristband.sleep_need) < 6 and abs(b[1] - cfg.wristband.sleep_stress) < 6


def test_wristband_nonwear_has_no_heart_rate(default_sim):
    T, st = default_sim.truth, default_sim.study.streams
    hr = st[st["measure"] == "HeartRate"]
    nw = T.nonwear.iloc[0]
    inside = hr[(hr["subject"] == nw["subject"]) & (hr["timestamp"] >= nw["start"]) & (hr["timestamp"] < nw["end"])]
    assert inside.empty
    steps = st[(st["measure"] == "Steps") & (st["subject"] == nw["subject"])
               & (st["timestamp"] >= nw["start"]) & (st["timestamp"] < nw["end"])]
    assert (steps["value"] == 0).all()


def test_null_wristband_is_uncoupled(null_sim):
    hr, _ = _hr_sleep(null_sim)
    c = centred(hr, ["hr", "stress_z"])
    assert abs(np.polyfit(c["stress_z"], c["hr"], 1)[0]) < 1.0           # vs 2.5 bpm/SD when coupled


# ---- brain maps -----------------------------------------------------------------------------------------------

def test_gtheory_recovers_planted_components(null_sim):
    t = null_sim.truth.map_truth(*ACT)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g = gtheory(null_sim.study.maps[ACT])[0]
    names = {"person": "person", "person_session": "personSession", "channel": "channel",
             "person_channel": "personChannel", "error": "residual"}
    for ours, theirs in names.items():
        assert g.var[theirs] == pytest.approx(t.variance.loc[ours, "realised"], rel=0.2, abs=0.03), ours
    assert abs(g.Rc_single - t.reliability.loc["realised", "Rc_single"]) < 0.04
    assert abs(g.R1F_single - t.reliability.loc["realised", "R1F_single"]) < 0.06
    # population and realised agree when nothing non-stationary was planted
    assert np.allclose(t.variance["population"], t.variance["realised"], rtol=0.35, atol=0.05)


def test_population_variance_includes_state_coupling():
    cfg = null_config(n_subjects=30, n_sessions=20)
    cfg.brain.fnirs_activation = replace(cfg.brain.fnirs_activation, coupling={"mood": 0.6}, coupling_spatial_sd=0.5)
    t = simulate_study(cfg).truth.map_truth(*ACT)
    v = t.variance
    assert v.loc["person_session", "population"] == pytest.approx(0.25 + 0.36)
    assert v.loc["error", "population"] == pytest.approx(1.0 + 0.36 * 0.25)
    assert v.loc["person_session", "realised"] == pytest.approx(v.loc["person_session", "population"], rel=0.25)


def test_state_coupling_within_and_between_person():
    cfg = null_config(n_subjects=40, n_sessions=12)
    cfg.brain.fnirs_activation = replace(cfg.brain.fnirs_activation, coupling={"mood": 0.5},
                                         trait_coupling={"mood": -0.6})
    sim = simulate_study(cfg)
    d = map_frame(sim)
    t = sim.truth.map_truth(*ACT)
    c = centred(d, ["y", "mood_z"])
    within = np.polyfit(c["mood_z"], c["y"], 1)[0]
    assert abs(within - 0.5 * t.patterns["coupling"].mean()) < 0.08
    person = d.groupby("subject")["y"].mean().to_frame().join(sim.truth.subjects.set_index("subject")["u_mood"])
    between = np.polyfit(person["u_mood"], person["y"], 1)[0]
    assert between < -0.3                                       # opposite sign to the within-person effect


def test_intervention_only_on_responsive_channels():
    cfg = null_config(n_subjects=12, n_sessions=12)
    cfg.brain.fnirs_activation = replace(cfg.brain.fnirs_activation, intervention=1.0)
    sim = simulate_study(cfg)
    T = sim.truth
    region = sim.study.meta["fnirs_channels"].set_index("label")["region"]
    assert sorted(T.responsive(*ACT)) == sorted(region[region.str.endswith("dlPFC")].index)
    d = map_frame(sim)
    diff = d.groupby(["subject", "treated"])[["resp", "other"]].mean().unstack("treated")
    resp = (diff[("resp", True)] - diff[("resp", False)]).mean()
    other = (diff[("other", True)] - diff[("other", False)]).mean()
    assert abs(resp - 1.0) < 0.3 and abs(other) < 0.25


def test_intervention_delay_and_ramp_profile():
    cfg = null_config(n_subjects=4, n_sessions=12)
    cfg.brain.fnirs_activation = replace(cfg.brain.fnirs_activation, intervention=1.0, delay=1, ramp=2)
    T = simulate_study(cfg).truth
    s = T.map_truth(*ACT).sessions
    k = int(T.subjects["switch_session"].iloc[0])
    prof = s[s["subject"] == T.subjects["subject"].iloc[0]].set_index("order")["intervention"]
    assert prof.loc[:k].eq(0).all()                              # nothing at the switch (delay 1)
    assert np.allclose(prof.loc[k + 1:k + 3].to_numpy(), [1 / 3, 2 / 3, 1.0])
    assert prof.loc[k + 3:].eq(1.0).all()


def test_change_point_visible():
    cfg = null_config(n_subjects=10, n_sessions=16)
    cfg.brain.fnirs_activation = replace(cfg.brain.fnirs_activation, change_prob=1.0, change_size=2.5)
    sim = simulate_study(cfg)
    d = map_frame(sim)
    planted = sim.truth.map_truth(*ACT).subjects.set_index("subject")["change_session"]
    hits = 0
    for s, g in d.groupby("subject"):
        y = g.sort_values("order")["y"].to_numpy()
        stat = [abs(y[k:].mean() - y[:k].mean()) * np.sqrt(k * (len(y) - k)) for k in range(1, len(y))]
        hits += int(np.argmax(stat) + 2) == planted[s]          # first changed session, 1-based
    assert hits >= 8


def test_growth_slope_recovered():
    cfg = null_config(n_subjects=12, n_sessions=16)
    cfg.brain.fnirs_activation = replace(cfg.brain.fnirs_activation, growth=0.2)
    d = map_frame(simulate_study(cfg))
    c = centred(d, ["y", "weeks"])
    assert abs(np.polyfit(c["weeks"], c["y"], 1)[0] - 0.2) < 0.04


def test_null_study_has_no_effects(null_sim):
    T = null_sim.truth
    for key, t in T.maps.items():
        assert (t.sessions[["coupling", "growth", "change", "intervention"]] == 0).all().all(), key
    d = map_frame(null_sim)
    diff = d.groupby(["subject", "treated"])["y"].mean().unstack().pipe(lambda x: x[True] - x[False])
    assert abs(diff.mean()) < 3 * diff.std(ddof=1) / np.sqrt(len(diff))
    c = centred(d, ["y", "mood_z", "stress_z"])
    assert abs(np.corrcoef(c["y"], c["mood_z"])[0, 1]) < 0.2
    assert T.behaviour_effects["intervention_drift"] == 0 and not T.behaviour_effects["drift_coupling"]


# ---- intervention versus time ---------------------------------------------------------------------------------

def _phase_model(sim):
    W = map_frame(sim)
    X = pd.get_dummies(W[["subject"]].assign(order=W["order"].astype(int).astype(str)), drop_first=True)
    X["treated"] = W["treated"].astype(float)
    X = sm.add_constant(X.astype(float))
    return W, X


def test_confounded_design_cannot_separate_treatment_from_time():
    sim = confounded_study(intervention=0.0, growth=0.1)
    W, X = _phase_model(sim)
    assert np.linalg.matrix_rank(X.to_numpy()) == X.shape[1] - 1   # treated is a function of session order
    pre_post = W.groupby("treated")["resp"].mean()
    assert pre_post[True] - pre_post[False] > 0.25                # a spurious "treatment effect" from growth


@pytest.mark.parametrize("effect", [0.0, 1.0])
def test_staggered_design_recovers_treatment(effect):
    est = []
    for seed in range(3):
        W, X = _phase_model(staggered_study(intervention=effect, growth=0.1, seed=seed))
        assert np.linalg.matrix_rank(X.to_numpy()) == X.shape[1]
        est.append(sm.OLS(W["resp"].to_numpy(), X).fit().params["treated"])
    assert abs(np.mean(est) - effect) < 0.3


# ---- behaviour ------------------------------------------------------------------------------------------------

def test_diffusion_simulator_matches_ez():
    rng = np.random.default_rng(0)
    n = 6000
    rt, ok = simulate_diffusion(np.full(n, 0.25), np.full(n, 0.12), np.full(n, 0.35), rng)
    ez = ezddm(rt, ok)
    assert ez.v == pytest.approx(0.25, rel=0.05)
    assert ez.a == pytest.approx(0.12, rel=0.1)
    assert ez.ter == pytest.approx(0.35, abs=0.02)


def test_session_ez_parameters_track_truth(default_sim):
    tr, truth = default_sim.trials, default_sim.truth.behaviour
    rows = [(s, e, t, c, ezddm(g["rt"], g["correct"]).v)
            for (s, e, t, c), g in tr.groupby(["subject", "session", "task", "condition"])]
    est = pd.DataFrame(rows, columns=["subject", "session", "task", "condition", "v_hat"]).merge(truth)
    est = est.dropna()
    assert np.corrcoef(est["v"], est["v_hat"])[0, 1] > 0.8
    assert abs((est["v_hat"] - est["v"]).median()) < 0.02


def test_behaviour_intervention_and_coupling_in_truth(default_sim):
    T = default_sim.truth
    b = T.behaviour[(T.behaviour["task"] == "NBack") & (T.behaviour["condition"] == "0-Back")]
    b = b.merge(T.visits, on=["subject", "session"])
    fit = smf.ols("v ~ C(subject) + weeks + treated + energy_z + stress_z", b).fit()
    e = T.behaviour_effects
    assert abs(fit.params["treated[T.True]"] - e["intervention_drift"]) < 0.015
    assert abs(fit.params["energy_z"] - e["drift_coupling"]["energy"]) < 0.006
    assert abs(fit.params["stress_z"] - e["drift_coupling"]["stress"]) < 0.006
