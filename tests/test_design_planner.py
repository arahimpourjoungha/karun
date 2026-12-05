"""Simulation-based power and design planning (precisionwear.planning)."""
import numpy as np
import pandas as pd
import pytest

from precisionwear import planning as pl
from precisionwear.planning.adapters import Adapter, Estimate, summary_statistics
from precisionwear.simulate.study import FNIRS_ACTIVATION

KEY = ("fnirs", "NBack", FNIRS_ACTIVATION)


def test_design_grid_expands_every_combination_and_validates():
    grid = pl.design_grid(n_subjects=[6, 12], n_sessions=[10, 20, 30], schedule="blocked")
    assert len(grid) == 6 and {d.schedule for d in grid} == {"blocked"}
    assert {(d.n_subjects, d.n_sessions) for d in grid} == {(n, s) for n in (6, 12) for s in (10, 20, 30)}
    with pytest.raises(TypeError, match="unknown design field"):
        pl.design_grid(people=[3])
    with pytest.raises(ValueError):
        pl.Design(schedule="alternating")
    with pytest.raises(ValueError):
        pl.Scenario(variance={"var_noise": 1.0})


def test_maps_engine_reproduces_the_full_simulator():
    sc, d = pl.Scenario(treatment=0.5, drift=0.1, coupling=0.3), pl.Design(n_subjects=3, n_sessions=6)
    fast, full = pl.generate(sc, d, 11), pl.generate(sc, d, 11, engine="simulate")
    a = np.array([m.measure for m in fast.study.maps[KEY]])
    b = np.array([m.measure for m in full.study.maps[KEY]])
    assert np.array_equal(a, b)
    fa = fast.study.features.set_index(["subject", "session", "measure"])["value"]
    fb = full.study.features.set_index(["subject", "session", "measure"])["value"].reindex(fa.index)
    assert np.allclose(fa, fb)


def test_effects_are_planted_in_within_person_sd_units():
    sc = pl.Scenario(treatment=1.0)
    g = pl.generate(sc, pl.Design(n_subjects=4, n_sessions=8, schedule="blocked"), 3)
    assert g.unit == pytest.approx(np.sqrt(0.25 + 1.0 / 6))           # dlPFC has 6 channels
    effect = g.truth.sessions["intervention"].to_numpy()
    assert set(np.round(np.unique(effect) / g.unit, 9)) == {0.0, 1.0}


def test_saturating_drift_and_missing_sessions():
    sc = pl.Scenario(drift=2.0, drift_shape="saturating", drift_tau=1.0)
    d = pl.Design(n_subjects=3, n_sessions=10, schedule="none")
    flat, drifted = pl.generate(sc.with_(drift=0.0), d, 5), pl.generate(sc, d, 5)
    key = ["subject", "session", "measure"]
    diff = (drifted.study.features.set_index(key)["value"] - flat.study.features.set_index(key)["value"]).dropna()
    weeks = drifted.skeleton.visits.set_index(["subject", "session"])["weeks"]
    expect = 2.0 * sc.unit() * (1 - np.exp(-weeks.reindex(diff.index.droplevel("measure")).to_numpy()))
    region = diff.index.get_level_values("measure").str.startswith("hbo_beta")
    assert np.allclose(diff[region], expect[region]) and np.allclose(diff[~region], 0)
    lost = pl.generate(sc, pl.Design(n_subjects=3, n_sessions=10, schedule="none", missing=0.5), 5)
    assert 0 < len(lost.study.sessions) < 30 and len(lost.study.maps[KEY]) == len(lost.study.sessions)


def test_rejection_rate_under_the_null_is_alpha():
    res = pl.power_analysis(pl.Scenario(), pl.Design(n_subjects=8, n_sessions=10), "order_adjusted", n_rep=120,
                            with_null=False, seed=1)
    row = res.table.iloc[0]
    assert row["refusal_rate"] == 0 and row["n_rep"] == 120
    assert abs(row["power"] - 0.05) < 3 * np.sqrt(0.05 * 0.95 / 120)
    assert row["power_mcse"] == pytest.approx(np.sqrt(row["power"] * (1 - row["power"]) / 119), rel=0.05)


def test_power_grows_with_effect_size_and_reports_bias_and_coverage():
    d = pl.Design(n_subjects=8, n_sessions=12)
    power = [pl.power_analysis(pl.Scenario(treatment=e), d, "order_adjusted", n_rep=30, with_null=False,
                               seed=2).table.iloc[0] for e in (0.0, 0.6, 1.6)]
    p = [r["power"] for r in power]
    assert all(b >= a - 0.05 for a, b in zip(p, p[1:])) and p[-1] > 0.9 and p[0] < 0.2
    big = power[-1]
    assert big["truth"] == 1.6 and abs(big["bias"]) < 4 * big["bias_mcse"] + 0.05
    assert 0.8 <= big["coverage"] <= 1.0


def test_null_and_effect_share_seeds_and_results_are_reproducible():
    sc, d = pl.Scenario(treatment=0.5), pl.Design(n_subjects=6, n_sessions=10)
    a = pl.power_analysis(sc, d, ["order_adjusted", "prepost"], n_rep=4, seed=7)
    b = pl.power_analysis(sc, d, ["order_adjusted", "prepost"], n_rep=4, seed=7, n_jobs=2)
    cols = ["rep", "hypothesis", "analysis", "estimate", "p"]
    pd.testing.assert_frame_equal(a.replicates[cols].sort_values(cols[:3]).reset_index(drop=True),
                                  b.replicates[cols].sort_values(cols[:3]).reset_index(drop=True))
    assert set(a.replicates["hypothesis"]) == {"effect", "null"}
    other = pl.Design(n_subjects=7, n_sessions=10)
    assert pl.replicate_seed(7, d, 0) != pl.replicate_seed(7, other, 0) != pl.replicate_seed(7, d, 1)


def test_refusals_are_reported_not_counted_as_failures_to_reject():
    grid = pl.design_grid(n_subjects=6, n_sessions=10, schedule=["blocked", "none"])
    t = pl.power_analysis(pl.Scenario(treatment=1.0), grid, "phase_period", n_rep=3).table
    assert (t["refusal_rate"] == 1).all() and (t["verdict"] == "refused").all() and t["power"].isna().all()
    assert t["reason"].str.contains("same time|schedules no treatment").all()


def test_blocked_design_under_curved_drift_is_biased_staggered_period_model_is_not():
    sc = pl.Scenario(treatment=0.0, drift=1.5, drift_shape="saturating", drift_tau=1.0)
    grid = pl.design_grid(n_subjects=12, n_sessions=16, schedule=["blocked", "staggered"])
    t = pl.power_analysis(sc, grid, ["prepost", "phase_period"], n_rep=12, with_null=False, seed=3).table
    t = t.set_index(["schedule", "analysis"])
    assert t.loc[("blocked", "prepost"), "bias"] > 0.25 and "biased" in t.loc[("blocked", "prepost"), "verdict"]
    assert t.loc[("blocked", "phase_period"), "verdict"] == "refused"
    assert abs(t.loc[("staggered", "phase_period"), "bias"]) < 0.25


def test_analytic_approximations():
    sc = pl.Scenario(treatment=0.5)
    blocked = pl.phase_power(sc, pl.Design(n_subjects=20, n_sessions=20, schedule="blocked"))
    assert not blocked["identified"] and np.isnan(blocked["power"])
    p = [pl.phase_power(sc, pl.Design(n_subjects=n, n_sessions=20))["power"] for n in (5, 10, 20, 40)]
    assert np.all(np.diff(p) > 0) and p[-1] > 0.9
    hetero = pl.phase_power(sc.with_(treatment_sd=0.5), pl.Design(n_subjects=20, n_sessions=20))
    assert hetero["se_true"] > hetero["se_model"]
    g = pl.generate(pl.Scenario(), pl.Design(n_subjects=3, n_sessions=5, schedule="none"), 0)
    assert pl.rc_expected(pl.Scenario())["expected"] == pytest.approx(g.truth.reliability.loc["population", "Rc"])
    weak = pl.Design(compliance=0.3)
    assert pl.ema_attenuation(pl.Scenario(), weak) < pl.ema_attenuation(pl.Scenario(), pl.Design(compliance=1.0))
    assert pl.coupling_power(pl.Scenario(coupling=0.3), pl.Design(n_subjects=40))["power"] > \
        pl.coupling_power(pl.Scenario(coupling=0.3), pl.Design(n_subjects=5))["power"]


def test_minimum_design_returns_the_cheapest_adequate_cells():
    grid = pl.design_grid(n_subjects=[4, 8, 16], n_sessions=[8, 16])
    best = pl.minimum_design(pl.Scenario(treatment=1.5), grid, "order_adjusted", target_power=0.8, n_rep=10,
                             with_null=False, seed=4)
    assert len(best) and best["cost"].is_monotonic_increasing and (best["power"] >= 0.8).all()
    evaluated = best.attrs["evaluated"]
    cheaper = evaluated[evaluated["cost"] < best["cost"].iloc[0]]
    assert (cheaper["power"] < 0.8).all()


def test_custom_adapters_can_be_registered():
    def mean_region(gen, settings):
        f = gen.study.features
        v = f.loc[f["measure"] == gen.scenario.feature, "value"].to_numpy()
        return summary_statistics(v / gen.unit, settings.alpha)

    ad = Adapter("test_mean_region", mean_region, lambda gen: np.nan, None, "treatment")
    pl.register_adapter(ad)
    try:
        with pytest.raises(ValueError, match="already registered"):
            pl.register_adapter(ad)
        t = pl.power_analysis(pl.Scenario(), pl.Design(n_subjects=3, n_sessions=5, schedule="none"),
                              "test_mean_region", n_rep=2).table
        assert t["analysis"].iloc[0] == "test_mean_region" and np.isnan(t["fpr"].iloc[0])
    finally:
        pl.ADAPTERS.pop("test_mean_region")
    assert isinstance(Estimate(), Estimate)


def test_plot_power_draws_curves_and_refusals():
    grid = pl.design_grid(n_subjects=[4, 6], n_sessions=8, schedule=["staggered", "blocked"])
    t = pl.power_analysis(pl.Scenario(treatment=1.0), grid, "phase_period", n_rep=2, with_null=False).table
    ax = pl.plot_power(t, hue="schedule")
    assert len(ax.lines) >= 2
