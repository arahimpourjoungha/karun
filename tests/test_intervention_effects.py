"""Per-person phase effects: g, bootstrap CI, permutation baseline, and the time confound."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from helpers_intervention import make_study  # noqa: E402

from precisionwear.intervention import TimeConfoundWarning, hedges_g, phase_effects  # noqa: E402


def test_hedges_g_matches_formula():
    rng = np.random.default_rng(0)
    t, b = rng.normal(1, 1, 6), rng.normal(0, 1, 9)
    sp = np.sqrt((5 * t.var(ddof=1) + 8 * b.var(ddof=1)) / 13)
    assert hedges_g(t, b) == pytest.approx((1 - 3 / (4 * 15 - 9)) * (t.mean() - b.mean()) / sp)
    assert np.isnan(hedges_g([1.0], b)) and np.isnan(hedges_g([2, 2, 2], [2, 2, 2]))


def test_planted_effect_recovered_with_ci_and_small_p():
    st = make_study(n_sessions=30, switch=15, n_features=12, effect=[1.5] * 6 + [0] * 6, rng=1)
    with pytest.warns(TimeConfoundWarning):
        E = phase_effects(st, n_boot=500, n_perm=500, rng=0)
    hit, null = E[E.measure < "f06"], E[E.measure >= "f06"]
    assert hit.g.mean() == pytest.approx(1.5, abs=0.35)
    assert (hit.g_low > 0).all() and (hit.q_perm < 0.05).all()
    assert null.excess_abs_g.median() < hit.excess_abs_g.min()
    assert set(E.columns) >= {"difference", "g", "g_low", "g_high", "null_abs_g", "excess_abs_g", "p_perm",
                              "q_perm", "r_phase_time"}


def test_permutation_baseline_reflects_small_sample_inflation_and_is_calibrated():
    # 7 baseline + 3 treatment sessions of pure noise: |g| by chance is around 0.5
    st = make_study(n_sessions=10, switch=7, n_features=300, rng=2)
    with pytest.warns(TimeConfoundWarning):
        E = phase_effects(st, n_boot=50, n_perm=400, rng=0)
    assert 0.4 < E.null_abs_g.median() < 0.65
    assert abs(E.excess_abs_g.median()) < 0.15
    assert 0.02 < (E.p_perm < 0.05).mean() < 0.09          # nominal 5% under no effect, no drift


def test_pure_drift_in_blocked_design_looks_significant_and_is_flagged():
    st = make_study(n_sessions=20, switch=10, n_features=20, drift=0.15, rng=3)
    with pytest.warns(TimeConfoundWarning, match="indistinguishable from drift"):
        E = phase_effects(st, n_boot=100, n_perm=500, rng=0)
    assert (E.q_perm < 0.05).mean() > 0.7          # no treatment effect planted, yet "significant"
    assert (E.r_phase_time > 0.8).all()


def test_refuses_when_too_few_sessions():
    st = make_study(n_sessions=6, switch=5, rng=0)
    with pytest.raises(ValueError, match="sessions in both arms"), pytest.warns(TimeConfoundWarning):
        phase_effects(st)
    with pytest.raises(ValueError, match="at least 2"):
        phase_effects(st, min_sessions=1)
