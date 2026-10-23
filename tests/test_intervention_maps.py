"""Treatment - baseline maps: per-channel session rule and one colour scale per task."""
import numpy as np
import pandas as pd
import pytest
from wnirs.analysis import SessionMeasure

from precisionwear import Study
from precisionwear.intervention import phase_maps


def _study(rng=0):
    rng = np.random.default_rng(rng)
    sessions, maps = [], {("fnirs", t, "hbo"): [] for t in ("flanker", "nback")}
    maps[("fnirs", "rest", "corr")] = []
    for sb, gain in (("s01", 1.0), ("s02", 3.0)):
        for k in range(12):
            treated = k >= 6
            sessions.append(dict(subject=sb, session=str(k + 1), phase="treatment" if treated else "baseline",
                                 order=k + 1.0, task="all"))
            for task in ("flanker", "nback"):
                v = rng.normal(0, 0.2, 10) + gain * (task == "nback")
                v[0] += 2.0 * treated
                if treated and k > 7:
                    v[9] = np.nan                       # channel 9 survives QC in only 2 treatment sessions
                maps[("fnirs", task, "hbo")].append(SessionMeasure(sb, str(k + 1), v, task))
            R = np.eye(4) + (0.3 * treated + rng.normal(0, 0.01, (4, 4))) * (1 - np.eye(4))
            maps[("fnirs", "rest", "corr")].append(SessionMeasure(sb, str(k + 1), R, "rest"))
    st = Study(sessions=pd.DataFrame(sessions))
    for (m, t, me), v in maps.items():
        st.add_maps(m, t, me, v)
    return st


def test_difference_map_and_channel_rule():
    P = phase_maps(_study(), "fnirs", "hbo", min_channel_sessions=3)
    M = P.maps.set_index(["subject", "task", "element"])
    assert M.loc[("s01", "flanker", 0), "difference"] == pytest.approx(2.0, abs=0.3)
    assert M.loc[("s01", "flanker", 0), "q"] < 0.001
    assert not M.loc[("s01", "flanker", 9), "drawn"] and np.isnan(M.loc[("s01", "flanker", 9), "difference"])
    assert M.loc[("s01", "flanker", 9), "n_treatment"] == 2
    assert M.loc[("pooled", "flanker", 0), "n_baseline"] == 2
    # one scale per task, shared by every subject's panels
    lim = P.scale.set_index("task")["limit"]
    assert lim["nback"] > lim["flanker"]
    assert phase_maps(_study(), "fnirs", "hbo", min_channel_sessions=2).maps.query("element == 9").drawn.all()


def test_connectivity_maps_use_upper_triangle():
    P = phase_maps(_study(), "fnirs", "corr")
    m = P.maps[P.maps.subject == "s01"]
    assert len(m) == 6 and (m.i < m.j).all()
    assert m.difference.to_numpy() == pytest.approx(0.3, abs=0.02)
    with pytest.raises(KeyError):
        phase_maps(_study(), "eeg", "corr")
