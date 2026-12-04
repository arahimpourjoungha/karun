"""Channel-level resting-state fNIRS: shapes, planted truth, physiology and the per-person fingerprint."""
import numpy as np
import pytest
from scipy.signal import welch
from wnirs.types import Hb

from precisionwear.simulate import physiology_weights, rest_cohort, resting_state
from precisionwear.simulate.fnirs_rest import random_edges, rest_layout, systemic_signal

SMALL = dict(n_long=8, n_short=3, duration=200.0)


def _long(hb):
    return hb.hbo[:, hb.is_long]


def test_full_layout_shapes_and_labels():
    hb, truth = resting_state(rng=0, duration=60.0)
    assert isinstance(hb, Hb)
    assert hb.hbo.shape == hb.hbr.shape == (240, 37)
    assert hb.is_long.sum() == 31 and (~hb.is_long).sum() == 6
    assert truth.w_long.shape == (31,) and truth.w_short.shape == (6,)
    assert np.all(truth.w_long > 0) and np.all(truth.w_short > 0)
    assert hb.usable.all() and hb.task == "Rest" and hb.fs == 4.0
    assert np.all(np.isfinite(hb.hbo))


def test_seeded_and_reproducible():
    a, _ = resting_state(rng=3, **SMALL)
    b, _ = resting_state(rng=3, **SMALL)
    c, _ = resting_state(rng=4, **SMALL)
    assert np.array_equal(a.hbo, b.hbo) and not np.array_equal(a.hbo, c.hbo)


def test_without_physiology_short_channels_are_noise_and_long_unit_scale():
    hb, truth = resting_state(rng=1, systemic=0.0, scale=1.0, **SMALL)
    assert truth.amplitude == 0.0
    assert np.all(hb.hbo[:, ~hb.is_long].std(0) < 0.1)
    assert np.allclose(_long(hb).std(0), 1.0, atol=0.05)


def test_systemic_signal_has_its_rhythms():
    fs = 10.0
    g, hz = systemic_signal(int(600 * fs), fs, rng=0)
    assert set(hz) == {"drift", "mayer", "respiration", "cardiac"}
    assert g.std() == pytest.approx(1.0)
    f, p = welch(g, fs, nperseg=1024)
    for k in ("mayer", "respiration", "cardiac"):
        near = np.abs(f - hz[k]) < 0.02
        away = (np.abs(f - hz[k]) > 0.15) & (np.abs(f - hz[k]) < 0.3) & (f > 0.15)
        assert p[near].max() > 3 * np.median(p[away]), k
    # cardiac is dropped when it would sit near Nyquist
    _, hz4 = systemic_signal(1000, 2.0, rng=0)
    assert "cardiac" not in hz4


def test_physiology_is_shared_through_the_weights():
    hb, truth = resting_state(rng=2, systemic=3.0, scale=1.0, n_long=10, n_short=3, duration=300.0)
    S = hb.hbo[:, ~hb.is_long]
    # short channels are almost pure systemic signal scaled by their weight
    for s in range(3):
        assert np.corrcoef(S[:, s], truth.systemic)[0, 1] > 0.99
        assert S[:, s].std() / truth.amplitude == pytest.approx(truth.w_short[s], rel=0.05)
    # long channels: covariance with g is a * w
    Y = _long(hb)
    cov = np.array([np.cov(Y[:, c], truth.systemic)[0, 1] for c in range(10)])
    assert np.corrcoef(cov, truth.amplitude * truth.w_long)[0, 1] > 0.9


def test_zero_lag_and_lagged_edges_are_planted():
    lagged = [(4, 5, 2)]
    hb, truth = resting_state(rng=5, systemic=0.0, zero_lag=[(1, 0)], lagged=lagged, coupling=1.0, scale=1.0,
                              same_ar=True, n_long=8, n_short=1, duration=600.0)
    assert truth.zero_lag == [(0, 1)] and truth.lagged == lagged
    Y = _long(hb)
    r = np.corrcoef(Y.T)
    assert r[0, 1] > 0.3
    assert abs(r[2, 3]) < 0.15
    # the target follows the source by `lag` samples (cross-correlation of the AR innovations)
    a = truth.ar[0]
    from scipy.signal import lfilter
    E = lfilter(np.r_[1.0, -a], [1.0], Y, axis=0)[10:]

    def xc(k):
        return np.corrcoef(E[k:, 4], E[:E.shape[0] - k, 5])[0, 1]
    assert xc(2) > 0.3 and abs(xc(0)) < 0.1
    A = truth.adjacency(8)
    assert A[0, 1] and A[1, 0] and A[4, 5] and A[5, 4] and A.sum() == 4
    D = truth.adjacency(8, directed=True)
    assert D[4, 5] and not D[5, 4] and D.sum() == 1


def test_motion_events_recorded():
    hb, truth = resting_state(rng=6, motion=3, shifts=2, **SMALL)
    assert list(truth.motion["kind"].value_counts().sort_index()) == [2, 3]
    assert truth.motion["onset"].is_monotonic_increasing
    calm, _ = resting_state(rng=6, **SMALL)
    assert np.abs(np.diff(hb.hbo, axis=0)).max() > 3 * np.abs(np.diff(calm.hbo, axis=0)).max()


def test_invalid_edges_and_weights_are_refused():
    with pytest.raises(ValueError, match="distinct long channels"):
        resting_state(rng=0, zero_lag=[(0, 8)], **SMALL)
    with pytest.raises(ValueError, match="at least one sample"):
        resting_state(rng=0, lagged=[(0, 1, 0)], **SMALL)
    with pytest.raises(ValueError, match="weights"):
        resting_state(rng=0, weights=(np.ones(3), np.ones(3)), **SMALL)


def test_physiology_weights_are_positive_smooth_and_person_specific():
    lay = rest_layout("full")
    w1, s1 = physiology_weights(lay, 0)
    w2, _ = physiology_weights(lay, 1)
    assert w1.shape == (31,) and s1.shape == (6,)
    assert np.all(w1 > 0) and abs(np.log(w1).mean()) < 0.4
    assert not np.allclose(w1, w2)
    flat, _ = physiology_weights(lay, 0, spread=0.0)
    assert np.allclose(flat, 1.0)


def test_random_edges_distinct_and_excluding():
    e = random_edges(10, 12, 0, exclude=[(0, 1), (3, 2)])
    assert len(set(e)) == 12 and all(i < j for i, j in e)
    assert (0, 1) not in e and (2, 3) not in e


def test_cohort_physiology_fingerprint_is_stable_within_person():
    recs, truth = rest_cohort(3, 2, differ="physiology", shared_edges=[(0, 1)], rng=0, n_long=6, n_short=2,
                              duration=60.0)
    assert [h.subject for h in recs] == ["P01", "P01", "P02", "P02", "P03", "P03"]
    t = list(truth["truth"])
    assert np.array_equal(t[0].w_long, t[1].w_long) and not np.array_equal(t[0].w_long, t[2].w_long)
    assert t[0].amplitude != t[1].amplitude                     # amplitude varies by session
    assert all(x.zero_lag == [(0, 1)] for x in t)               # identical brains


def test_cohort_brain_differs_shares_physiology():
    recs, truth = rest_cohort(3, 2, differ="brain", n_edges=2, rng=1, n_long=6, n_short=2, duration=60.0)
    t = list(truth["truth"])
    assert all(np.array_equal(t[0].w_long, x.w_long) for x in t)
    assert t[0].zero_lag == t[1].zero_lag and t[0].zero_lag != t[2].zero_lag
    with pytest.raises(ValueError):
        rest_cohort(2, 2, differ="nothing", n_long=4, n_short=1)
