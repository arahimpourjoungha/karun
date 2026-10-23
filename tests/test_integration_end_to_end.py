"""The whole package end to end: simulate, write raw files, rebuild a Study from them alone, analyse, check truth.

Runs ``examples/end_to_end.py`` on a small study (4 subjects x 10 sessions, one task, fNIRS quality control
off and a non-robust GLM for speed). The checks are the ones the example prints, plus the interface
conventions the pipeline depends on.
"""
import importlib.util
import warnings
from pathlib import Path

import numpy as np
import pytest

import precisionwear as pw

_EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "end_to_end.py"


def _load():
    spec = importlib.util.spec_from_file_location("end_to_end", _EXAMPLE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def e2e(tmp_path_factory):
    ex = _load()
    cfg = ex.config(4, 10, tasks=("NBack",), seed=7)
    sim = pw.simulate_study(cfg)
    root = tmp_path_factory.mktemp("raw")
    ex.write(sim, root, eeg_seconds=30.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pw.PrecisionwearWarning)
        rebuilt = ex.rebuild(root, fnirs_options={"qc": False, "glm_options": {"method": "ar"}})
        res = ex.analyse(rebuilt.study, n_perm=200)
    return ex, sim, rebuilt, res, ex.compare(res, rebuilt.study, sim)


def test_study_is_rebuilt_from_raw_files_alone(e2e):
    _, sim, rebuilt, _, _ = e2e
    st = rebuilt.study
    assert (rebuilt.fnirs_log["status"] == "ok").all() and len(rebuilt.fnirs_log) == 40
    assert rebuilt.eeg_files["session"].notna().all()                        # every EEG file found its session
    assert len(st.sessions) == 40 and not st.sessions.duplicated(["subject", "session", "task"]).any()
    assert (st.sessions.sort_values(["subject", "order"]).groupby("subject")["session"]
            .apply(lambda s: list(s.astype(int)) == list(range(1, 11)))).all()
    phase = st.sessions.set_index(["subject", "session"])["phase"]
    planted = sim.study.sessions.drop_duplicates(["subject", "session"]).set_index(["subject", "session"])["phase"]
    assert (phase.sort_index() == planted.sort_index()).all()
    assert set(st.streams["modality"]) == {"wristband", "ema"}
    cov = rebuilt.alignment.summary().set_index("feature")
    assert cov.loc["HRV_RMSSD", "rule"] == "previous_night" and cov.loc["stressed", "rule"] == "nearest"
    assert (cov["sessions_with_value"] >= 0.8 * cov["sessions_total"]).all()


def test_simulated_and_rebuilt_studies_share_names(e2e):
    _, sim, rebuilt, _, _ = e2e
    brain = sim.study.features[sim.study.features["modality"].isin(["fnirs", "eeg"])]
    have = set(zip(rebuilt.study.features["modality"], rebuilt.study.features["measure"]))
    assert set(zip(brain["modality"], brain["measure"])) <= have
    assert set(sim.study.maps) <= set(rebuilt.study.maps)


def test_design_gate_follows_the_design(e2e):
    _, _, rebuilt, res, _ = e2e
    ok = res["available"].set_index("analysis")["ok"]
    assert ok["coupling"] and ok["fingerprint"] and ok["change_detection"]
    assert not ok["coupling_between"]                                       # 4 people cannot give it
    assert np.isnan(res["coupling"].table["beta_between"]).all()
    assert pw.available_analyses(rebuilt.study).equals(res["available"])


def test_recovered_quantities_match_truth(e2e):
    ex, sim, rebuilt, res, report = e2e
    r = report.set_index("quantity")
    assert report["ok"].all(), report.loc[~report["ok"], ["quantity", "recovered", "planted"]]
    for key in (("fnirs", "NBack", "hbo_beta/task"), ("eeg", "NBack", "alpha_log_abs")):
        assert ex.calibration(rebuilt.study, sim, key)[1] > 0.99           # the raw files encode the planted maps
    for name in ("fNIRS", "EEG"):
        for coef in ("Rc", "R1F"):
            row = r.loc[f"{name} {coef} (one channel), raw / planted"]
            assert abs(row["recovered"] - row["planted"]) < 0.1, (name, coef)
    within = res["coupling"].table.set_index("x")["beta_within"]
    assert within["ema:mood"] > 0 > within["ema:stress"]
