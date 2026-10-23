import numpy as np
import pytest

from helpers_longitudinal import MAP_KEY, feature_study, map_study
from precisionwear.design import DesignError, DesignOverrideWarning
from precisionwear.longitudinal import (fingerprint, icc_curve, plan_sessions, reliability_curve, sessions_for,
                                        spearman_brown)


def _identity_maps(rng, n_subj, n_sess, rho, n_el=60):
    """Each person has a fixed pattern; single-session map reliability is ``rho``."""
    return map_study(rng, n_subj, n_sess, n_el, var_pc=rho, var_e=1 - rho)


def test_curve_rises_with_sessions_and_beats_between_person_null():
    st = _identity_maps(np.random.default_rng(0), 3, 12, 0.3)
    cur = reliability_curve(st, MAP_KEY, n_iter=100, rng=1)
    assert set(cur["subject"]) == {"s01", "s02", "s03"}
    for _, g in cur.groupby("subject"):
        assert g["r"].is_monotonic_increasing
        assert (g["r"] > g["null_r"] + 0.2).all() and (g["p_perm"] < 0.05).all()
    # the between-person null sits at zero because the patterns are person-specific
    assert abs(cur["null_r"].mean()) < 0.1


def test_curve_for_one_person_has_no_between_person_null():
    st = _identity_maps(np.random.default_rng(0), 1, 12, 0.3)
    cur = reliability_curve(st, MAP_KEY, n_iter=50, rng=1)
    assert cur["null_r"].isna().all()
    with pytest.raises(DesignError, match="reliability_null"):
        reliability_curve(st, MAP_KEY, null="between", n_iter=50)


def test_fingerprint_chance_counts_sessions_not_subjects():
    # 2 people x 4 sessions: each session has 7 candidates, 3 of them the same person
    st = _identity_maps(np.random.default_rng(2), 2, 4, 0.5)
    fp = fingerprint(st, MAP_KEY, n_perm=200, rng=0)
    assert fp.chance == pytest.approx(3 / 7)
    assert fp.id_accuracy == 1.0


def test_fingerprint_chance_with_unequal_sessions():
    st = _identity_maps(np.random.default_rng(3), 3, 5, 0.5)
    maps = st.maps[MAP_KEY]
    st.maps[MAP_KEY] = [m for m in maps if not (m.subject == "s03" and int(m.session) > 2)]
    fp = fingerprint(st, MAP_KEY, n_perm=100, rng=0)
    # 5+5+2 sessions; candidates 11 each; same-person 4, 4, 1
    assert fp.chance == pytest.approx((10 * 4 / 11 + 2 * 1 / 11) / 12)


def test_fingerprint_on_noise_is_at_chance():
    accs, chance = [], None
    for seed in range(15):
        st = map_study(np.random.default_rng(seed), 4, 4, 30, var_e=1.0)
        fp = fingerprint(st, MAP_KEY, n_perm=200, rng=seed)
        accs.append(fp.id_accuracy)
        chance = fp.chance
    assert chance == pytest.approx(3 / 15)
    assert abs(np.mean(accs) - chance) < 0.08


def test_fingerprint_refuses_one_person_even_with_override():
    st = _identity_maps(np.random.default_rng(0), 1, 10, 0.5)
    with pytest.raises(DesignError, match="fingerprint is not defined"):
        fingerprint(st, MAP_KEY)
    with pytest.warns(DesignOverrideWarning), pytest.raises(ValueError, match="at least 2 subjects"):
        fingerprint(st, MAP_KEY, override=True)


def test_fingerprint_on_feature_profiles():
    rng = np.random.default_rng(4)
    trait = rng.normal(0, 1, (5, 1, 6))
    items = trait + rng.normal(0, 0.4, (5, 8, 6))
    st = feature_study({f"item{j}": items[:, :, j] for j in range(6)})
    fp = fingerprint(st, [f"item{j}" for j in range(6)], n_perm=200, rng=0)
    assert fp.id_accuracy > 0.9 and fp.pval < 0.01


def test_icc_curve_tracks_spearman_brown():
    # with person-specific patterns the per-element ICC of a k-average follows SB of rho
    st = map_study(np.random.default_rng(5), 25, 8, 40, var_p=0.0, var_pc=0.4, var_e=0.6)
    icc = icc_curve(st, MAP_KEY, rng=0)
    for _, row in icc.iterrows():
        assert row["icc"] == pytest.approx(spearman_brown(0.4, row["k"]), abs=0.12)
    st1 = _identity_maps(np.random.default_rng(0), 2, 8, 0.4)
    with pytest.raises(DesignError, match="icc_curve needs 3"):
        icc_curve(st1, MAP_KEY)


def test_spearman_brown_and_sessions_for():
    assert spearman_brown(0.5, 1) == pytest.approx(0.5)
    assert spearman_brown(0.5, 3) == pytest.approx(0.75)
    assert sessions_for(0.3, 0.8) == 10                     # 9.33 rounded up
    assert sessions_for(0.9, 0.8) == 1
    assert np.isinf(sessions_for(0.0, 0.8))
    k = sessions_for(0.25, 0.9)
    assert spearman_brown(0.25, k) >= 0.9 > spearman_brown(0.25, k - 1)


def test_planner_recovers_planted_single_session_reliability():
    rho = 0.3
    st = _identity_maps(np.random.default_rng(6), 3, 16, rho, n_el=150)
    plan = plan_sessions(st, MAP_KEY, target=0.8, n_iter=150, rng=0)
    per = plan.per_subject
    assert np.all(np.abs(per["rho"] - rho) < 0.08)
    assert (per["rho_lo"] <= per["rho"]).all() and (per["rho"] <= per["rho_hi"]).all()
    assert (per["k_lo"] <= per["k_needed"]).all() and (per["k_needed"] <= per["k_hi"]).all()
    assert 6 <= plan.k_median <= 15                         # truth: 10
    proj = plan.projection[plan.projection.subject == "s01"]
    assert proj["reliability"].is_monotonic_increasing


def test_planner_needs_enough_sessions():
    st = _identity_maps(np.random.default_rng(0), 1, 3, 0.3)
    with pytest.raises(DesignError, match="at least 4 sessions"):
        plan_sessions(st, MAP_KEY)


def test_fingerprint_and_icc_on_a_two_session_test_retest_study():
    """Two sessions per person is a test-retest study: the gate lets it through and both analyses run."""
    st = map_study(np.random.default_rng(5), 8, 2, 40, var_pc=1.0, var_e=0.5)
    fp = fingerprint(st, MAP_KEY)
    assert fp.id_accuracy > 0.8 and fp.pval < 0.05
    icc = icc_curve(st, MAP_KEY)
    assert len(icc) >= 1
