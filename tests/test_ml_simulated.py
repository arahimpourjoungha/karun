"""Forecasting skill read against what the simulator planted.

demo_study: mood follows a person-specific VAR(1) with cross-lags from stress
and energy, measured by EMA and coupled to wristband HR, sleep and HRV, and
shifted by treatment. null_study: each state keeps only its own
autoregression; nothing couples to anything. Mood is the target (happy and
reverse-scored sad).

What must hold:
* demo: learned models beat persistence and the person mean, and stay at or
  below the oracle (the forecast from the true latent VAR);
* demo: the oracle beats the person AR(1) baseline -- there is predictability
  beyond the target's own past to be found;
* null: the oracle does *not* beat AR(1) (its own autoregression is all
  there is) and neither does any learned model, and no modality is called
  informative;
* a model fed a near-copy of the target "beats" the oracle, which is how a
  leak shows itself when the structural refusal has been bypassed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")  # the [ml] extra

from karun.ml import (IdiographicLinear, PooledLinear, evaluate, expected_states, modality_ablation,
                              permutation_importance)

from helpers_ml import mood_dataset, simulated

SEEDS = (0, 1)
DAILY = ("history", "ema", "wristband", "design")


def _summary(ds, model, protocol):
    return evaluate(ds, model, protocol).summary().set_index("against")


def _learned(ds):
    """Pooled ridge on the daily modalities; brain and behaviour come every ~4 days and add noise features."""
    return PooledLinear(modalities=DAILY)


def test_oracle_expectation_matches_the_planted_var():
    sim = simulated("demo")
    ez = expected_states(sim.truth)
    d = sim.truth.daily.merge(ez, on=["subject", "date"], suffixes=("", "_hat"))
    d = d[d.treated == 0].dropna(subset=["mood_hat"])
    resid = d["mood_z"] - d["mood_hat"]
    r2 = 1 - resid.var() / d["mood_z"].var()
    # the innovation variance in z units is Q_mood / sd_mood^2 per person; R^2 must match 1 - that
    expected = np.mean([1 - dy.Q[0, 0] / dy.Sigma[0, 0] for dy in sim.truth.dynamics.values()])
    assert r2 == pytest.approx(expected, abs=0.06)


@pytest.fixture(scope="module")
def skill():
    """Skill against each baseline: (study, seed, model) -> summary indexed by baseline."""
    out = {}
    for kind in ("demo", "null"):
        for seed in SEEDS:
            ds = mood_dataset(kind, seed)
            out[kind, seed, "oracle"] = _summary(ds, IdiographicLinear(modalities=("oracle",)), "within")
            out[kind, seed, "hybrid"] = _summary(ds, _learned(ds), "hybrid")
            out[kind, seed, "loso"] = _summary(ds, _learned(ds), "loso")
            out[kind, seed, "idio_history"] = _summary(ds, IdiographicLinear(modalities=("history",)), "within")
    return out


def _mean(skill, kind, model, against="ar1"):
    return float(np.mean([skill[kind, s, model].loc[against, "skill"] for s in SEEDS]))


@pytest.mark.parametrize("seed", SEEDS)
def test_demo_learned_models_beat_the_naive_baselines(skill, seed):
    learned = skill["demo", seed, "hybrid"]
    assert learned.loc["persistence", "skill"] > 0.15 and learned.loc["persistence", "p_t"] < 0.01
    assert learned.loc["person_mean", "skill"] > 0.05 and learned.loc["person_mean", "p_t"] < 0.05


def test_demo_has_headroom_beyond_ar1_and_learned_skill_stays_below_it(skill):
    """Ceiling estimates at this size have an SE of ~0.02, hence means over seeds and a tolerance."""
    ceiling = _mean(skill, "demo", "oracle")
    assert ceiling > 0.015                                             # the cross-lags are there to be found
    assert ceiling > _mean(skill, "null", "oracle") + 0.015
    for model in ("hybrid", "loso"):
        assert _mean(skill, "demo", model) <= ceiling + 0.03


@pytest.mark.parametrize("seed", SEEDS)
def test_null_nothing_beats_the_ar1_baseline(skill, seed):
    assert abs(skill["null", seed, "oracle"].loc["ar1", "skill"]) < 0.03   # own autoregression is the ceiling
    for model in ("hybrid", "loso", "idio_history"):
        s = skill["null", seed, model].loc["ar1"]
        assert s["skill"] < 0.03 and not (s["ci_low"] > 0)


def test_null_no_modality_is_called_informative():
    ds = mood_dataset("null", 0)
    abl = modality_ablation(ds, PooledLinear(), "hybrid", variants=("add",))
    assert set(abl.modality) >= {"ema", "wristband", "fnirs", "eeg", "behaviour"}
    assert (abl["q"] > 0.05).all()
    ev = evaluate(ds.drop_modalities(["oracle"]), PooledLinear(), "hybrid")
    perm = permutation_importance(ev, ds.drop_modalities(["oracle"]), n_repeats=2)
    other = perm[perm.group != "history"]
    assert (other["q"] > 0.05).all()
    assert perm.set_index("group").loc["history", "q"] < 0.05           # the AR part is genuinely used


def test_demo_permutation_finds_the_coupled_modalities():
    ds = mood_dataset("demo", 0).drop_modalities(["oracle"])
    ev = evaluate(ds, PooledLinear(), "hybrid")
    perm = permutation_importance(ev, ds, n_repeats=3).set_index("group")
    assert perm.loc["history", "q"] < 0.05
    informative = perm.loc[["ema", "wristband"], "importance"].max()
    noise = perm.loc[["fnirs", "eeg", "behaviour"], "importance"].abs().max()
    assert informative > 0.01 and informative > noise


def test_a_leak_beats_the_oracle():
    ds = mood_dataset("demo", 0)
    noisy = ds.y + 0.3 * np.random.default_rng(0).standard_normal(len(ds))
    leaky = ds.add_feature("wristband:disguised[lag1]", noisy, modality="wristband", lag=1, kind="within")
    oracle = _summary(ds, IdiographicLinear(modalities=("oracle",)), "within").loc["ar1", "skill"]
    leak = _summary(leaky, PooledLinear(modalities=("history", "wristband")), "hybrid").loc["ar1", "skill"]
    assert leak > oracle + 0.3


def test_session_target_runs_and_respects_baselines():
    """Next-session brain feature: rows are session days; lags never reach the session day itself."""
    from karun.ml import daily_panel, make_dataset
    sim = simulated("demo")
    panel = daily_panel(sim.study)
    target = panel.columns.query("modality == 'fnirs'")["column"].iloc[0]
    ds = make_dataset(panel, target, lags=1)
    sessions = sim.study.sessions.assign(date=pd.to_datetime(sim.study.sessions.start).dt.normalize())
    on_session = ds.rows.merge(sessions[["subject", "date"]].drop_duplicates(), on=["subject", "date"])
    assert len(on_session) == len(ds)
    with pytest.raises(ValueError, match="min_train"):
        evaluate(ds, PooledLinear(), "hybrid")                           # ~19 sessions each, default 20
    s = evaluate(ds, PooledLinear(), "hybrid", min_train=8, step=2).summary().set_index("against")
    assert np.isfinite(s["skill"]).all() and (s["n_subjects"] == 12).all()
