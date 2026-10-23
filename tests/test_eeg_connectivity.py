import warnings

import numpy as np
import pytest

from precisionwear.eeg import (MEASURES, InsufficientDataError, connectivity, connectivity_set, measure_catalogue,
                               preprocess, robust_measures, volume_conduction_check)
from precisionwear.eeg.synthetic import simulate_recording, simulate_sources

FS = 250.0


def test_catalogue_flags():
    assert set(robust_measures()) == {"imcoh", "pli", "wpli", "aec_orth"}
    assert {"coh", "plv", "aec"} == {k for k, m in MEASURES.items() if not m.robust}
    cat = measure_catalogue()
    assert cat.robust.iloc[0] and not cat.robust.iloc[-1]
    assert MEASURES["imcoh"].signed and not MEASURES["wpli"].signed


@pytest.fixture(scope="module")
def check():
    return volume_conduction_check(rng=0).set_index("measure")


def test_pure_mixing_fools_zero_lag_measures_only(check):
    # one source, six electrodes, no coupling anywhere
    for m in ("coh", "plv", "aec"):
        assert check.loc[m, "mixing"] > 0.8, m
    for m in ("imcoh", "wpli", "aec_orth"):
        assert check.loc[m, "mixing"] < 0.05, m
    # PLI has an all-positive small-sample floor (|mean of +/-1 signs|) of
    # roughly sqrt(2 / (pi * n_epochs)); with 119 epochs that is ~0.07
    assert check.loc["pli", "mixing"] < 0.12


def test_lagged_coupling_detected_by_every_measure(check):
    assert (check["lagged"] > 0.5).all(), check
    # robust measures separate the two scenarios by an order of magnitude
    r = check[check.robust]
    assert (r.lagged / r.mixing > 6).all()


def test_wpli_unbiased_under_pure_mixing():
    """Independent sources mixed instantaneously: wPLI edges should be centred on zero."""
    g = np.random.default_rng(5)
    means, sds = [], []
    for _ in range(12):
        L = g.uniform(0.2, 1.0, (6, 3))
        rec = simulate_recording(L, simulate_sources(int(60 * FS), FS, 3, g), FS, g)
        v = connectivity(rec, "wpli", "alpha").edges().value
        means.append(v.mean())
        sds.append(v.std())
    # edges of one recording are correlated, so recordings are the unit of replication
    se = np.std(means, ddof=1) / np.sqrt(len(means))
    assert abs(np.mean(means)) < 3 * se + 0.005
    assert max(sds) < 0.05


def test_imcoh_sign_encodes_lead_and_lag():
    g = np.random.default_rng(1)
    L = np.eye(2)
    src = simulate_sources(int(60 * FS), FS, 2, g, coupling=[(0, 1, 0.025, 2.0)])
    c = connectivity(simulate_recording(L, src, FS, g), "imcoh", "alpha")
    assert c.matrix[0, 1] == pytest.approx(-c.matrix[1, 0])
    assert abs(c.matrix[0, 1]) > 0.5
    flipped = connectivity(simulate_recording(L, src[:, ::-1], FS, g), "imcoh", "alpha")
    assert np.sign(flipped.matrix[0, 1]) == -np.sign(c.matrix[0, 1])


def test_bad_channels_and_artefacts_are_respected():
    g = np.random.default_rng(2)
    rec = simulate_recording(g.uniform(0.2, 1, (5, 3)), simulate_sources(int(90 * FS), FS, 3, g), FS, g,
                             channels=list("abcde"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pp = preprocess(rec, mains=None)
    pp = pp.replace(bad_channels=np.array([0, 0, 1, 0, 0], bool))
    res = connectivity_set(pp, ["coh", "wpli", "aec"], ["alpha", "theta", (15.0, 25.0)])
    assert set(res) == {(m, b) for m in ("coh", "wpli", "aec") for b in ("alpha", "theta", "15-25Hz")}
    for c in res.values():
        assert np.isnan(c.matrix[2]).all() and np.isnan(c.matrix[:, 2]).all()
        assert np.isnan(np.diag(c.matrix)).all()
        assert np.isfinite(c.matrix[0, 1])
    art = np.zeros(pp.n_samples, bool)
    art[: int(80 * FS)] = True
    with pytest.raises(InsufficientDataError, match="clean"):
        connectivity(pp.replace(artefact=art), "wpli")
