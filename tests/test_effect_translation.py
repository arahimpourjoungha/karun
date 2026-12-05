"""Cohen's d / Hedges' g translated into AUC, success-rate difference and NNT (Kraemer & Kupfer 2006)."""
import numpy as np
import pytest
from scipy import stats

from helpers_intervention import make_study
from precisionwear.intervention import (auc_mann_whitney, auc_to_d, auc_to_srd, d_to_auc, d_to_nnt,
                                        effect_translation, interpret_effect, phase_effects, srd_to_nnt)


def test_known_values_of_the_translation():
    assert d_to_auc(0) == pytest.approx(0.5)
    assert d_to_auc(0.8) == pytest.approx(stats.norm.cdf(0.8 / np.sqrt(2)))
    assert d_to_auc(0.8) == pytest.approx(0.714, abs=1e-3)
    assert auc_to_srd(0.714) == pytest.approx(0.428)
    assert d_to_nnt(0.8) == pytest.approx(1 / (2 * stats.norm.cdf(0.8 / np.sqrt(2)) - 1))
    assert srd_to_nnt(0.0) == np.inf and srd_to_nnt(-0.25) == pytest.approx(-4)
    assert auc_to_d(d_to_auc(1.3)) == pytest.approx(1.3)


def test_simulated_auc_matches_the_normal_formula():
    rng = np.random.default_rng(0)
    for d in (0.2, 0.8, 1.6):
        a = auc_mann_whitney(rng.standard_normal(3000) + d, rng.standard_normal(3000))
        assert a == pytest.approx(float(d_to_auc(d)), abs=0.02)


def test_mann_whitney_auc_counts_ties_half_and_ignores_nan():
    assert auc_mann_whitney([1, 2], [1, 2]) == pytest.approx(0.5)
    assert auc_mann_whitney([3, 4, np.nan], [1, 2]) == 1.0
    assert np.isnan(auc_mann_whitney([], [1.0]))


def test_effect_translation_intervals_cover_and_are_ordered():
    rng = np.random.default_rng(1)
    r = effect_translation(rng.standard_normal(40) + 0.8, rng.standard_normal(40), n_boot=500, rng=2)
    assert r["auc_mw_low"] < r["auc_mw"] < r["auc_mw_high"]
    assert r["auc_mw_low"] < float(d_to_auc(0.8)) < r["auc_mw_high"]
    assert r["srd"] == pytest.approx(2 * r["auc_mw"] - 1) and r["nnt"] == pytest.approx(1 / r["srd"])
    assert r["auc_normal"] == pytest.approx(float(d_to_auc(r["g"])))


def test_interpret_effect_reads_in_both_directions():
    pos, neg = interpret_effect(0.5), interpret_effect(-0.5)
    assert pos.auc == pytest.approx(1 - neg.auc) and pos.nnt == pytest.approx(-neg.nnt)
    assert "treat" in str(pos) and "harm" in str(neg)
    assert "no number needed" in str(interpret_effect(0.0))


def test_phase_effects_carries_the_clinical_columns_backward_compatibly():
    st = make_study(n_subjects=1, n_sessions=20, switch=10, n_features=2, effect=[1.5, 0.0], rng=3)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = phase_effects(st, n_boot=200, n_perm=200, rng=0)
    assert {"g", "g_low", "g_high", "p_perm", "q_perm"} <= set(out.columns)            # unchanged
    assert {"auc", "auc_low", "auc_high", "srd", "nnt", "auc_mw"} <= set(out.columns)
    np.testing.assert_allclose(out["auc"], d_to_auc(out["g"]))
    assert (out["auc_low"] <= out["auc"]).all() and (out["auc"] <= out["auc_high"]).all()
    assert out.loc[out.measure == "f00", "auc_mw"].iloc[0] > 0.75
