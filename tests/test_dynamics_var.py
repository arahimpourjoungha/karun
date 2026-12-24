import warnings

import numpy as np
import pytest
from helpers_dynamics import A3, mask, simulate_var

from karun.dynamics import (DynamicsError, InsufficientDataError, SmallSampleWarning, UnstableVARWarning,
                                    bootstrap_var, fit_var, granger_tests, impulse_response, select_order)

NULL = np.diag([0.5, 0.3, 0.4])


@pytest.fixture(autouse=True)
def _quiet_small_samples():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SmallSampleWarning)
        yield


def test_recovers_planted_matrix_with_long_series():
    rng = np.random.default_rng(0)
    S = np.array([[1, .4, 0], [.4, 1, .3], [0, .3, 1]])
    f = fit_var(simulate_var(A3, 2000, rng, sigma=S), variables=["a", "b", "c"])
    np.testing.assert_allclose(f.coefs[0], A3, atol=0.06)
    np.testing.assert_allclose(f.sigma, S, atol=0.1)
    P = np.linalg.inv(S)
    true_pcor = -P / np.sqrt(np.outer(np.diag(P), np.diag(P)))
    np.testing.assert_allclose(f.contemporaneous[np.triu_indices(3, 1)], true_pcor[np.triu_indices(3, 1)], atol=0.06)
    assert f.stable and f.spectral_radius == pytest.approx(0.4, abs=0.05)
    tab = f.temporal_network()
    assert len(tab) == 9 and set(tab.columns) >= {"source", "target", "lag", "coef", "se", "p"}
    assert tab.query("source == 'a' and target == 'b'").p.item() < 1e-6


def test_error_shrinks_with_length_and_ci_widths_are_honest():
    """Mean |A_hat - A| and bootstrap CI width over replicates, by series length.

    Planted A3 (3 variables). Typical values: T=20 MAE 0.21, width 0.97;
    T=50 MAE 0.11, width 0.55; T=200 MAE 0.05, width 0.26. Coverage of the
    95% residual-bootstrap interval stays near nominal at every T, which is
    what "noisy but honest" means.
    """
    rng = np.random.default_rng(1)
    res = {}
    for T in (20, 50, 200):
        mae, width, cover = [], [], []
        for r in range(40):
            f = fit_var(simulate_var(A3, T, rng))
            b = bootstrap_var(f, 200, rng=rng)
            mae.append(np.abs(f.coefs[0] - A3).mean())
            width.append((b.upper - b.lower).mean())
            cover.append(((b.lower[0] <= A3) & (A3 <= b.upper[0])).mean())
        res[T] = np.mean(mae), np.mean(width), np.mean(cover)
    assert res[20][0] > 0.15 and res[200][0] < 0.07
    assert res[20][0] > res[50][0] > res[200][0]
    assert res[20][1] > 0.8 and res[20][1] / res[200][1] > 2.5      # width ~ 1/sqrt(T)
    for T, (_, _, c) in res.items():
        assert 0.85 <= c <= 0.99, (T, c)


def test_gappy_series_only_uses_lag_respecting_pairs():
    rng = np.random.default_rng(2)
    Y = mask(simulate_var(A3, 400, rng), 0.3, rng)
    f = fit_var(Y)
    ok = np.isfinite(Y)
    assert f.n_obs == int((ok[1:].all(1) & ok[:-1].all(1)).sum())
    np.testing.assert_allclose(f.coefs[0], A3, atol=0.15)


def test_bic_selects_planted_order():
    rng = np.random.default_rng(3)
    A = np.stack([[[0.3, 0], [0, 0.2]], [[0.4, 0], [0.3, 0.3]]])
    Y = simulate_var(A, 400, rng)
    tab = select_order(Y, max_p=4)
    assert tab.sort_values("bic").p.iloc[0] == 2
    f = fit_var(Y, "bic", max_p=4)
    assert f.p == 2 and f.coefs.shape == (2, 2, 2)
    np.testing.assert_allclose(f.coefs, A, atol=0.12)


def test_order_selection_skips_unidentified_orders():
    Y = simulate_var(A3, 15, np.random.default_rng(4))
    assert select_order(Y, max_p=4).p.max() <= 2


def test_unstable_fit_is_flagged():
    rng = np.random.default_rng(5)
    A = np.array([[1.02, 0.0], [0.1, 0.5]])
    Y = simulate_var(A, 120, rng, burn=0)
    with pytest.warns(UnstableVARWarning):
        f = fit_var(Y)
    assert not f.stable and f.spectral_radius > 0.97
    assert fit_var(simulate_var(A3, 120, rng)).stable


def test_refuses_when_pairs_cannot_identify_the_model():
    Y = simulate_var(A3, 7, np.random.default_rng(6))
    with pytest.raises(InsufficientDataError, match="lagged pairs"):
        fit_var(Y)
    with pytest.warns(SmallSampleWarning):
        warnings.simplefilter("always", SmallSampleWarning)
        fit_var(simulate_var(A3, 15, np.random.default_rng(6)))


def test_impulse_response_matches_matrix_powers_and_orthogonalisation():
    f = fit_var(simulate_var(A3, 300, np.random.default_rng(7)))
    irf = impulse_response(f, 5)
    np.testing.assert_allclose(irf[3], np.linalg.matrix_power(f.coefs[0], 3))
    o = impulse_response(f, 5, orthogonal=True)
    np.testing.assert_allclose(o[0], np.linalg.cholesky(f.sigma))
    lo, hi = bootstrap_var(f, 200, rng=0).irf(5)
    assert lo.shape == (6, 3, 3) and np.all(lo <= hi)
    assert lo[1, 1, 0] > 0                      # y0 -> y1 response excludes zero at h=1


def test_lasso_zeros_null_edges_and_ridge_shrinks():
    pytest.importorskip("sklearn")  # the [ml] extra
    rng = np.random.default_rng(8)
    Y = simulate_var(A3, 300, rng)
    Y = (Y - Y.mean(0)) / Y.std(0)
    ols, las = fit_var(Y), fit_var(Y, penalty="lasso", alpha="bic")
    zero = A3 == 0
    assert np.mean(las.coefs[0][zero] == 0) >= 0.5
    assert np.all(las.coefs[0][~zero] != 0)
    rid = fit_var(Y, penalty="ridge", alpha=200.0)
    assert np.abs(rid.coefs).sum() < np.abs(ols.coefs).sum()
    assert np.isnan(rid.se).all()
    with pytest.raises(DynamicsError):
        granger_tests(rid)
    assert bootstrap_var(las, 20, rng=0).draws.shape == (20, 1, 3, 3)


def test_block_bootstrap_runs_and_brackets_the_estimate():
    f = fit_var(simulate_var(A3, 120, np.random.default_rng(9)))
    b = bootstrap_var(f, 300, method="block", rng=1)
    assert np.all((b.lower <= f.coefs + 0.05) & (f.coefs - 0.05 <= b.upper))
    assert 0.9 <= b.prop_stable <= 1
    assert {"lower", "upper", "excludes_zero"} <= set(b.table().columns)


def test_granger_false_positive_rate_under_diagonal_null():
    """Cross edges of a diagonal-only VAR, T = 40, 120 people x 6 edges.

    Typical: surrogate 0.045, analytic 0.06 (analytic gets more liberal as
    autocorrelation grows; 0.08 at AR 0.8, T = 30).
    """
    rng = np.random.default_rng(10)
    ps, pa = [], []
    for _ in range(120):
        f = fit_var(simulate_var(NULL, 40, rng))
        g = granger_tests(f, method="surrogate", rng=rng)
        cross = g.source != g.target
        assert (g.null[cross] == "circular-shift").all() and (g.null[~cross] == "analytic").all()
        ps += list(g.p[cross])
        pa += list(granger_tests(f).p[cross])
    fpr_s, fpr_a = np.mean(np.array(ps) < 0.05), np.mean(np.array(pa) < 0.05)
    assert 0.02 <= fpr_s <= 0.08, fpr_s     # binomial sd ~ 0.008 at 720 tests
    assert 0.02 <= fpr_a <= 0.10, fpr_a


def test_granger_detects_planted_edge():
    rng = np.random.default_rng(11)
    hits = [granger_tests(fit_var(simulate_var(A3, 100, rng)), method="surrogate", rng=rng)
            .query("source == 'y0' and target == 'y1'").p.item() < 0.05 for _ in range(20)]
    assert np.mean(hits) > 0.7


def test_surrogate_resolution_warning_for_short_series():
    f = fit_var(simulate_var(A3, 20, np.random.default_rng(12)))
    with pytest.warns(SmallSampleWarning, match="smallest attainable"):
        warnings.simplefilter("always", SmallSampleWarning)
        g = granger_tests(f, method="surrogate")
    assert g.p[g.source != g.target].min() >= 1 / 16


def test_lasso_without_scikit_learn_names_the_extra(monkeypatch):
    import importlib.util

    from karun.errors import MissingExtraError
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "sklearn" else real(name, *a))
    Y = np.random.default_rng(0).normal(size=(40, 2))
    with pytest.raises(MissingExtraError, match=r"karun\[ml\]"):
        fit_var(Y, penalty="lasso", alpha="bic")
