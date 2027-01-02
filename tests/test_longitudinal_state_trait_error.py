import numpy as np
import pytest

from helpers_longitudinal import feature_study
from karun.design import DesignError
from karun.longitudinal import state_trait, state_trait_error


def _scale(rng, n_subj=40, n_sess=20, k=4, trait=1.0, state=0.5, error=0.8, item_trait=0.0, phi=0.0):
    T = rng.normal(0, np.sqrt(trait), (n_subj, 1))
    S = np.zeros((n_subj, n_sess))
    S[:, 0] = rng.normal(0, np.sqrt(state), n_subj)
    for t in range(1, n_sess):
        S[:, t] = phi * S[:, t - 1] + rng.normal(0, np.sqrt(state * (1 - phi ** 2)), n_subj)
    vals = {f"ema:item{j}": T + S + rng.normal(0, np.sqrt(item_trait), (n_subj, 1)) + 0.3 * j
            + rng.normal(0, np.sqrt(error), (n_subj, n_sess)) for j in range(k)}
    return feature_study(vals), list(vals)


def test_recovers_planted_components():
    st, items = _scale(np.random.default_rng(0), item_trait=0.2)
    r = state_trait_error(st, items)
    v = r.components.set_index("component")["variance"]
    assert v["trait"] == pytest.approx(1.0, rel=0.5)             # 40 people: SE of a unit variance ~0.23
    assert v["state"] == pytest.approx(0.5, rel=0.15)
    assert v["error"] == pytest.approx(0.8, rel=0.1)
    assert v["item_trait"] == pytest.approx(0.2, rel=0.5)
    one, mean = r.table.set_index("items").loc[1], r.table.set_index("items").loc[4]
    assert mean["reliability"] > one["reliability"]
    assert np.isclose(one[["trait_pct", "item_trait_pct", "state_pct", "error_pct"]].sum(), 100)
    assert np.isclose(one["consistency"] + one["occasion_specificity"] + one["item_trait_pct"] / 100
                      / one["reliability"], 1)


def test_one_level_split_counts_error_as_state():
    st, items = _scale(np.random.default_rng(1), state=0.1, error=1.5)
    r = state_trait_error(st, items).table.set_index("items").loc[1]
    assert r["naive_within_pct"] > 45 and r["state_pct"] < 10
    naive = state_trait(st, items[0]).by_measure["pct_within"].iloc[0]
    assert naive == pytest.approx(r["naive_within_pct"], abs=12)


def test_pure_noise_has_no_state():
    st, items = _scale(np.random.default_rng(2), state=0.0)
    r = state_trait_error(st, items)
    assert r.table["state_pct"].iloc[0] < 2


def test_needs_two_items_and_two_people():
    st, items = _scale(np.random.default_rng(3), n_subj=1)
    with pytest.raises(DesignError, match="state_trait_error"):
        state_trait_error(st, items)
    with pytest.raises(ValueError, match="two items"):
        state_trait_error(st, items[:1])


@pytest.mark.parametrize("phi", [0.0, 0.5])
def test_state_carry_over_is_corrected_for_error(phi):
    est, naive = [], []
    for seed in range(5):
        st, items = _scale(np.random.default_rng(10 + seed), n_sess=20, state=0.5, error=1.5, phi=phi)
        r = state_trait_error(st, items)
        est.append(r.carry_over); naive.append(r.carry_over_naive)
    assert np.mean(est) == pytest.approx(phi, abs=0.08)
    if phi > 0:
        assert np.mean(naive) < phi - 0.15                  # attenuated by error and centring
    assert r.state_variance_stationary == pytest.approx(0.5, rel=0.4)
