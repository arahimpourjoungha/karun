import warnings

import numpy as np
import pytest
from helpers_dynamics import A3, NAMES, simulate_panel, simulate_var, study_from_arrays

from precisionwear.dynamics import Panel, PersonSeries, SmallSampleWarning, lagged_chain, make_panel


@pytest.fixture(autouse=True)
def _quiet_small_samples():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SmallSampleWarning)
        yield


def test_planted_chain_is_found_from_a_study():
    """sleep_t -> stress_{t+1} (0.3) -> pfc_{t+2} (-0.3), 20 people x 30 sessions with skips."""
    rng = np.random.default_rng(0)
    arrays = {f"p{i:02d}": simulate_var(A3, 30, rng) for i in range(20)}
    skip = {sid: list(rng.choice(30, 3, replace=False)) for sid in arrays}
    panel = make_panel(study_from_arrays(arrays, skip=skip), NAMES, standardise=True)
    r = lagged_chain(panel, ["sleep", "stress", "pfc"], [1, 1], rng=1)
    assert r.p_chain < 0.01
    assert r.pooled.mean_coef.tolist() == pytest.approx([0.25, -0.25], abs=0.12)
    assert r.indirect < 0
    assert set(r.links.columns) >= {"subject", "link", "coef", "t", "n", "p"}
    assert len(r.persons) == 20 and r.persons.p_chain.between(0, 1).all()


def test_pooled_chain_false_positive_rate_with_autocorrelated_null():
    """Strongly autocorrelated, independent series: rotation keeps the chain test near nominal.

    Typical: 0.04-0.06 over 150 replicates of 12 people x T = 30.
    """
    null = np.diag([0.7, 0.7, 0.7])
    rng = np.random.default_rng(1)
    link_p, chain_p = [], []
    for _ in range(150):
        panel, _, _ = simulate_panel(null, 12, 30, rng)
        r = lagged_chain(panel, ["y0", "y1"], 1, n_surrogates=400, rng=rng)
        link_p.append(r.p_chain)
        chain_p.append(lagged_chain(panel, ["y0", "y1", "y2"], [1, 1], n_surrogates=400, rng=rng).p_chain)
    assert 0.015 <= np.mean(np.array(link_p) < 0.05) <= 0.10
    assert np.mean(np.array(chain_p) < 0.05) <= 0.06          # intersection-union: conservative


def test_broken_chain_is_not_supported():
    """Only the first link is planted; the chain must not be called."""
    A = np.array([[0.4, 0, 0], [0.4, 0.3, 0], [0, 0, 0.3]])
    panel, _, _ = simulate_panel(A, 20, 40, np.random.default_rng(2))
    r = lagged_chain(panel, ["y0", "y1", "y2"], rng=3)
    assert r.pooled.p.iloc[0] < 0.01
    assert r.p_chain == r.pooled.p.max() and r.p_chain > 0.01


def test_lag_two_link_and_validation():
    rng = np.random.default_rng(4)
    A = np.stack([np.diag([0.3, 0.3]), np.array([[0, 0], [0.5, 0]])])    # y0 -> y1 at lag 2 only
    panel = Panel([PersonSeries(f"s{i}", simulate_var(A, 40, rng), ["y0", "y1"]) for i in range(10)], ["y0", "y1"])
    assert lagged_chain(panel, ["y0", "y1"], 2, rng=0).pooled.mean_coef.item() == pytest.approx(0.5, abs=0.15)
    with pytest.raises(ValueError, match="lags"):
        lagged_chain(panel, ["y0", "y1"], [1, 1])
    with pytest.raises(KeyError):
        lagged_chain(panel, ["y0", "nope"])
