"""process_recordings end to end on wnirs's own synthetic tablet recordings (skipped when unavailable)."""
from __future__ import annotations

import sys
import warnings
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import wnirs

from precisionwear.fnirs import ProcessingWarning, process_recordings

_WNIRS_TESTS = Path(wnirs.__file__).resolve().parents[1] / "tests"
if not (_WNIRS_TESTS / "synthetic.py").is_file():
    pytest.skip("wnirs's synthetic recording writer is not available", allow_module_level=True)
sys.path.insert(0, str(_WNIRS_TESTS))
from synthetic import FAULTY_CHANNELS, write_tablet_recording  # noqa: E402

SUBJECTS, N_SES = ("90001", "90002"), 2


@pytest.fixture(scope="module")
def processed(tmp_path_factory):
    root = tmp_path_factory.mktemp("fnirs")
    files = []
    for i, subj in enumerate(SUBJECTS):
        for k in range(N_SES):
            when = datetime(2026, 1, 5, 9 + i) + timedelta(days=7 * k)
            files.append(write_tablet_recording(root / subj, "NBack", subject=subj, session=k + 1, start=when,
                                                duration=150.0, seed=10 * i + k).sensor_file)
    rest = write_tablet_recording(root / "90001", "Rest", subject="90001", session=1,
                                  start=datetime(2026, 1, 5, 9, 20), duration=90.0, seed=99).sensor_file
    broken = root / "90001" / "NBack_SensorData_Session3_90001_20260120_090000.csv"
    broken.write_text("this is not a sensor file\n")
    with pytest.warns(ProcessingWarning) as caught:
        out = process_recordings([*files, rest, broken], connectivity=("HbO", "HbR"))
    return out, caught, files


def test_log_reports_each_file(processed):
    out, caught, files = processed
    status = out.log.set_index("file").status
    assert (status[[str(f) for f in files]] == "ok").all()
    assert (status == "no_conditions").sum() == 1 and (status == "failed").sum() == 1
    assert any("could not be processed" in str(w.message) for w in caught)
    assert (out.log.loc[out.log.status == "ok", "n_long"] == 31).all()


def test_faulty_channels_are_excluded_from_every_map(processed):
    out, _, _ = processed
    for rec in out.results:
        assert not rec.usable[list(FAULTY_CHANNELS.values())].any()
    long = out.results[0].is_long
    in_long = np.cumsum(long) - 1
    faulty = in_long[list(FAULTY_CHANNELS.values())]
    maps = out.study.session_measures("fnirs", "NBack", "hbo_beta/2-Back-0-Back")
    assert len(maps) == len(SUBJECTS) * N_SES
    for m in maps:
        assert np.isnan(m.measure[faulty]).all()
        assert np.isfinite(m.measure).sum() == long.sum() - len(FAULTY_CHANNELS)


def test_harder_condition_gives_the_larger_prefrontal_response(processed):
    out, _, _ = processed
    W = out.study.wide(task="NBack")
    for region in ("dlPFC", "vlPFC", "FP"):
        assert (W[f"fnirs:hbo_beta/2-Back-0-Back/{region}"] > 0).all()
    np.testing.assert_allclose(W["fnirs:usable_fraction"], 27 / 31)


def test_sessions_and_connectivity_maps(processed):
    out, _, _ = processed
    s = out.study.sessions
    assert len(s) == len(SUBJECTS) * N_SES + 1
    nb = s[(s.task == "NBack") & (s.subject == "90002")].sort_values("order")
    assert nb.start.tolist() == [datetime(2026, 1, 5, 10), datetime(2026, 1, 12, 10)]
    assert ((nb.end - nb.start).dt.total_seconds().between(140, 150)).all()
    rest = out.study.session_measures("fnirs", "Rest", "hbo_z/connectivity")
    assert len(rest) == 1 and rest[0].measure.shape == (31, 31)
    assert len(out.study.session_measures("fnirs", "NBack", "hbr_z/connectivity")) == len(SUBJECTS) * N_SES
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out.study.summary()
