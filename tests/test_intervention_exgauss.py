"""Ex-Gaussian features from trial tables."""
import numpy as np
import pandas as pd
import pytest

from karun import Study
from karun.intervention import exgauss_features, fit_exgauss


def _rt(rng, n, mu=0.45, sigma=0.05, tau=0.15):
    return rng.normal(mu, sigma, n) + rng.exponential(tau, n)


def test_fit_recovers_parameters():
    mu, sigma, tau = fit_exgauss(_rt(np.random.default_rng(0), 2000))
    assert mu == pytest.approx(0.45, abs=0.01) and sigma == pytest.approx(0.05, abs=0.01)
    assert tau == pytest.approx(0.15, rel=0.08)
    assert np.isnan(fit_exgauss(np.ones(5))[0])


def test_features_track_a_change_in_the_tail_not_the_bulk():
    rng = np.random.default_rng(1)
    taus = [0.20] * 5 + [0.10] * 5                                      # treatment halves the lapses
    rows = []
    for k, tau in enumerate(taus):
        rt = _rt(rng, 200, tau=tau) * 1000
        correct = rng.random(200) > 0.05
        rows.append(pd.DataFrame(dict(subject="s01", session=str(k + 1), task="gonogo", rt=rt, correct=correct)))
    T = pd.concat(rows + [pd.DataFrame(dict(subject="s01", session="1", task="gonogo", rt=[50.0, 9000.0],
                                            correct=True))], ignore_index=True)
    F = exgauss_features(T, rt_scale=1e-3)
    W = F.pivot(index="session", columns="measure", values="value").loc[[str(i + 1) for i in range(10)]]
    assert W.exg_tau.to_numpy()[:5].mean() == pytest.approx(0.20, rel=0.15)
    assert W.exg_tau.to_numpy()[5:].mean() == pytest.approx(0.10, rel=0.2)
    assert abs(W.exg_mu.to_numpy()[:5].mean() - W.exg_mu.to_numpy()[5:].mean()) < 0.03
    assert W.exg_n_trials.iloc[0] == (T[(T.session == "1")].correct & T.rt.between(150, 5000)).sum()
    st = Study(sessions=pd.DataFrame(dict(subject="s01", session=[str(i + 1) for i in range(10)],
                                          order=range(1, 11), task="gonogo")))
    st.add_features(F)
    assert "behaviour:exg_tau" in st.wide().columns


def test_too_few_trials_and_all_responses():
    rng = np.random.default_rng(2)
    T = pd.DataFrame(dict(subject="s01", session="1", rt=_rt(rng, 20), correct=True))
    F = exgauss_features(T).set_index("measure")["value"]
    assert np.isnan(F["exg_tau"]) and F["exg_n_trials"] == 20
    T2 = pd.DataFrame(dict(subject="s01", session="1", rt=_rt(rng, 100)))
    F2 = exgauss_features(T2, correct=None).set_index("measure")["value"]
    assert np.isfinite(F2["exg_tau"])
    with pytest.raises(ValueError, match="missing"):
        exgauss_features(T2)
