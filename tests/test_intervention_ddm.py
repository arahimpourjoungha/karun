"""EZ-diffusion features from trial tables."""
import numpy as np
import pandas as pd
import pytest

from precisionwear import Study
from precisionwear.intervention import CeilingWarning, ddm_features


def _diffusion_trials(v, a, ter, n, rng, s=0.1, dt=1e-3):
    """Two-boundary Wiener process started midway, Euler steps."""
    x, rt = np.full(n, a / 2), np.full(n, np.nan)
    hit_upper = np.zeros(n, bool)
    for step in range(1, 5000):
        live = np.isnan(rt)
        if not live.any():
            break
        x[live] += v * dt + s * np.sqrt(dt) * rng.normal(size=live.sum())
        done = live & ((x >= a) | (x <= 0))
        rt[done], hit_upper[done] = step * dt + ter, x[done] >= a
    return rt, hit_upper


def _trials(drifts, rng=0):
    rng = np.random.default_rng(rng)
    rows = []
    for k, v in enumerate(drifts):
        rt, ok = _diffusion_trials(v, 0.12, 0.3, 300, rng)
        rows.append(pd.DataFrame(dict(subject="s01", session=str(k + 1), task="flanker", rt=rt * 1000,
                                      correct=ok)))
    return pd.concat(rows, ignore_index=True)


def test_parameters_recovered_and_added_as_features():
    drifts = [0.15] * 4 + [0.3] * 4
    F = ddm_features(_trials(drifts), rt_scale=1e-3)
    W = F.pivot(index="session", columns="measure", values="value").loc[[str(i + 1) for i in range(8)]]
    assert W.ddm_v.to_numpy()[:4].mean() == pytest.approx(0.15, rel=0.2)
    assert W.ddm_v.to_numpy()[4:].mean() == pytest.approx(0.3, rel=0.2)
    assert W.ddm_a.mean() == pytest.approx(0.12, rel=0.15) and W.ddm_ter.mean() == pytest.approx(0.3, abs=0.03)
    st = Study(sessions=pd.DataFrame(dict(subject="s01", session=[str(i + 1) for i in range(8)], order=range(1, 9),
                                          phase=["baseline"] * 4 + ["treatment"] * 4, task="flanker")))
    st.add_features(F)
    assert "behaviour:ddm_v" in st.wide().columns


def test_ceiling_warning_and_input_checks():
    T = pd.DataFrame(dict(subject="s01", session=np.repeat(["1", "2"], 50), rt=np.linspace(0.3, 0.9, 100),
                          correct=True))
    with pytest.warns(CeilingWarning, match="lower bounds"):
        F = ddm_features(T)
    assert (F[F.measure == "ddm_edge_corrected"].value == 1).all()
    with pytest.raises(ValueError, match="missing"):
        ddm_features(T.drop(columns="rt"))
