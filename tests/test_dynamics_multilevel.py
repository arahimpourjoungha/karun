import warnings

import numpy as np
import pytest
from helpers_dynamics import A3, simulate_panel

from precisionwear.dynamics import DataWarning, InsufficientDataError, SmallSampleWarning, fit_mlvar, fit_var


@pytest.fixture(scope="module")
def panel():
    """40 people, T = 50, 10% missed sessions, person matrices A3 + N(0, 0.1^2), varying means."""
    return simulate_panel(A3, 40, 50, np.random.default_rng(0), sd=0.1, missing=0.1, mean_sd=1.0)


def test_recovers_group_matrix(panel):
    """Typical: off-diagonal |error| < 0.03; autoregressive effects ~0.05 low (Nickell + Hurwicz bias)."""
    p, As, _ = panel
    r = fit_mlvar(p)
    off = ~np.eye(3, dtype=bool)
    assert np.abs(r.fixed - A3)[off].max() < 0.06
    assert np.all(np.diag(r.fixed) - np.diag(A3) > -0.12)
    assert np.all(np.diag(r.fixed) < np.diag(A3) + 0.03)          # bias is downward, as documented
    assert r.fixed_p[1, 0] < 1e-4 and r.fixed_p[2, 1] < 1e-4
    assert 0.04 < r.random_sd.mean() < 0.16 and r.random_sd.max() < 0.25     # planted 0.1; single SDs are noisy
    tab = r.fixed_table()
    assert len(tab) == 9 and tab.query("source == 'y0' and target == 'y1'").coef.item() == pytest.approx(0.3, abs=0.06)
    assert r.n_persons == 40 and all(f.converged for f in r.fits)


def test_blups_beat_separate_person_fits(panel):
    p, As, _ = panel
    r = fit_mlvar(p)
    P = np.stack([r.person[s] for s in p.subjects])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SmallSampleWarning)
        sep = np.stack([fit_var(s).coefs[0] for s in p])
    assert np.abs(P - As).mean() < np.abs(sep - As).mean()
    assert np.corrcoef((P - A3).ravel(), (As - A3).ravel())[0, 1] > 0.3
    assert set(r.person_table().columns) == {"subject", "source", "target", "coef"}


def test_between_network_reflects_person_means():
    rng = np.random.default_rng(1)
    p, _, mus = simulate_panel(A3, 60, 30, rng, sd=0.05, mean_sd=1.0)
    for s, m in zip(p, mus):                 # plant a between-person association y0 ~ y2 in the means
        s.means = np.array([m[0], m[1], m[0] + 0.3 * m[2]])
    r = fit_mlvar(p, correlated=False)
    assert r.between[0, 2] > 0.8 and abs(r.between[0, 1]) < 0.35
    np.testing.assert_allclose(np.diag(r.contemporaneous), 1)
    assert np.abs(r.contemporaneous[np.triu_indices(3, 1)]).max() < 0.15      # innovations were independent


def test_refuses_with_too_few_people():
    p, _, _ = simulate_panel(A3, 3, 30, np.random.default_rng(2))
    with pytest.raises(InsufficientDataError, match="at least 5"):
        fit_mlvar(p)
    q, _, _ = simulate_panel(A3, 8, 30, np.random.default_rng(3))
    with pytest.warns(DataWarning, match="unreliable"):
        fit_mlvar(q, correlated=False)
