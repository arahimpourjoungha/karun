import numpy as np
import pytest

from helpers_longitudinal import feature_study
from karun.coupling import time_varying_coupling
from karun.coupling.time_varying import spline_basis
from karun.design import DesignError


def _study(rng, slope, n_subj=8, n_sess=30, drift=0.0):
    """y = slope(t) * x + person intercept + drift * t (shared by x and y) + noise."""
    t = np.arange(n_sess)
    x = rng.normal(size=(n_subj, n_sess)) + drift * t
    b = slope(t / (n_sess - 1))
    y = b * (x - x.mean(1, keepdims=True)) + rng.normal(0, 1, (n_subj, 1)) + drift * t \
        + rng.normal(0, 0.5, (n_subj, n_sess))
    return feature_study({"fnirs:dlpfc": y, "ema:mood": x})


def test_basis_sums_to_one_and_reuses_knots():
    t = np.linspace(0, 20, 41)
    B, k = spline_basis(t, 6)
    assert B.shape == (41, 6) and np.allclose(B.sum(1), 1)
    B2, _ = spline_basis(t[::3], 6, knots=k)
    assert np.allclose(B2, B[::3])
    with pytest.raises(ValueError):
        spline_basis(t, 3)


def test_recovers_a_rising_coupling():
    res = time_varying_coupling(_study(np.random.default_rng(0), lambda u: 0.1 + 0.8 * u), "mood", "dlpfc")
    assert res.p_constant < 1e-6 and res.df_test == 3
    start, end = res.at([0, 29])["beta"]
    assert abs(start - 0.1) < 0.15 and abs(end - 0.9) < 0.15
    c = res.curve
    assert ((c["lo"] <= c["beta"]) & (c["beta"] <= c["hi"])).all()


def test_constant_coupling_is_not_rejected_too_often():
    rej = [time_varying_coupling(_study(np.random.default_rng(s), lambda u: 0.5 + 0 * u, n_subj=6, n_sess=20),
                                 "mood", "dlpfc").p_constant < 0.05 for s in range(40)]
    assert np.mean(rej) <= 0.15
    res = time_varying_coupling(_study(np.random.default_rng(99), lambda u: 0.5 + 0 * u), "mood", "dlpfc")
    assert abs(res.beta_constant["estimate"] - 0.5) < 0.1


def test_shared_drift_does_not_pose_as_coupling():
    res = time_varying_coupling(_study(np.random.default_rng(5), lambda u: 0 * u, drift=0.2), "mood", "dlpfc")
    assert res.curve["beta"].abs().max() < 0.3 and res.p_constant > 0.01


def test_serial_residuals_and_days_axis():
    res = time_varying_coupling(_study(np.random.default_rng(6), lambda u: 0.2 + 0.6 * u), "mood", "dlpfc",
                                residual="car1", time="start")
    assert res.residual == "car1" and res.p_constant < 0.01


def test_gate_needs_ten_ordered_sessions():
    st = _study(np.random.default_rng(7), lambda u: 0 * u, n_subj=3, n_sess=8)
    with pytest.raises(DesignError, match="time_varying_coupling"):
        time_varying_coupling(st, "mood", "dlpfc")
