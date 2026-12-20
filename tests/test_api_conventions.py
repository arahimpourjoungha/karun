"""The package-wide conventions: one exception/warning hierarchy, one time axis, one way to name a feature."""
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import karun as kr
from karun import align, coupling, design, dynamics, eeg, fnirs, intervention, io, longitudinal
from karun.conventions import check_time_axis, resolve_feature
from karun.errors import InsufficientDataError, KarunError, KarunWarning


@pytest.mark.parametrize("cls", [design.DesignError, intervention.UnidentifiedEffectError, dynamics.DynamicsError,
                                 dynamics.InsufficientDataError, eeg.InsufficientDataError, eeg.EEGFormatError,
                                 io.ema.UnknownDirectionError, kr.core.SchemaError])
def test_errors_share_a_base_and_stay_value_errors(cls):
    assert issubclass(cls, KarunError) and issubclass(cls, ValueError)


@pytest.mark.parametrize("cls", [design.DesignOverrideWarning, intervention.TimeConfoundWarning,
                                 intervention.CeilingWarning, dynamics.SmallSampleWarning, dynamics.DataWarning,
                                 dynamics.UnstableVARWarning, fnirs.ProcessingWarning, io.ReaderWarning,
                                 io.TimeZoneWarning, align.AlignmentWarning, longitudinal.SessionGapWarning,
                                 eeg.VolumeConductionWarning, eeg.ArtefactWarning, eeg.MainsWarning,
                                 eeg.SkippedRecordingWarning, eeg.TimingWarning, eeg.MontageWarning])
def test_warnings_share_a_base(cls):
    assert issubclass(cls, KarunWarning) and issubclass(cls, UserWarning)


def test_refusals_and_data_shortages_are_one_family_each():
    assert issubclass(intervention.UnidentifiedEffectError, design.DesignError)
    assert issubclass(dynamics.InsufficientDataError, InsufficientDataError)
    assert issubclass(eeg.InsufficientDataError, InsufficientDataError)
    assert issubclass(dynamics.UnstableVARWarning, RuntimeWarning)          # kept for existing filters


def test_import_is_light_and_subpackages_load_on_demand():
    code = ("import sys, karun as kr; heavy = [m for m in ('torch', 'karun.ml', "
            "'karun.simulate', 'karun.eeg') if m in sys.modules]; print(heavy); "
            "kr.coupling; kr.simulate_study; print('karun.simulate' in sys.modules, 'torch' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split("\n")
    assert out[0] == "[]" and out[1] == "True False"
    assert {"Study", "simulate_study", "demo_study", "available_analyses", "ml", "coupling"} <= set(dir(kr))
    with pytest.raises(AttributeError):
        kr.no_such_thing


def test_available_analyses_is_the_design_catalogue():
    sim = kr.demo_study(n_subjects=3, n_sessions=4)
    a = kr.available_analyses(sim.study)
    assert a.equals(design.available(sim.study)) and {"analysis", "ok"} <= set(a.columns)


def test_time_axis_is_checked_the_same_way_everywhere():
    study = kr.demo_study(n_subjects=4, n_sessions=8).study
    msg = "time must be 'order' or 'start'"
    with pytest.raises(ValueError, match=msg):
        check_time_axis("days")
    with pytest.raises(ValueError, match=msg):
        intervention.design_diagnostic(study, time="days")
    with pytest.raises(ValueError, match=msg):
        coupling.lagged_coupling(study, "behaviour:accuracy", "fnirs:hbo_beta/task/dlPFC", time="days")
    W = pd.DataFrame({"subject": ["a"] * 4, "start": pd.to_datetime(["2026-01-01 09:00", "2026-01-02 15:00",
                                                                     "2026-01-03 10:00", "2026-01-05 11:00"]),
                      "ema:x": [1.0, 2.0, 3.0, 4.0]})
    panel = dynamics.make_panel(W, ["x"], time="start")                     # "start" is the calendar axis here too
    assert panel.time_unit == "day" and panel["a"].T == 5 and np.isnan(panel["a"].values[3, 0])


def test_one_feature_must_resolve_uniquely_filters_take_all():
    labels = ["ema:stress", "wristband:stress", "ema:happy"]
    assert resolve_feature(labels, "happy") == "ema:happy"
    assert resolve_feature(labels, "wristband:stress") == "wristband:stress"
    with pytest.raises(ValueError, match="ambiguous"):
        resolve_feature(labels, "stress")
    with pytest.raises(KeyError):
        resolve_feature(labels, "sad")
    sessions = pd.DataFrame({"subject": "a", "session": [str(k) for k in range(1, 7)],
                             "start": pd.date_range("2026-01-01", periods=6)})
    rng = np.random.default_rng(0)
    feats = pd.DataFrame([{"subject": "a", "session": str(k), "modality": m, "measure": "stress",
                           "value": rng.normal()} for k in range(1, 7) for m in ("ema", "wristband")])
    st = kr.Study(sessions=sessions, features=feats)
    assert {"ema:stress", "wristband:stress"} <= set(st.wide(measures=["stress"]))          # a filter keeps both
    with pytest.raises(ValueError, match="ambiguous"):
        longitudinal.feature_wide(st, "stress")                                             # one feature: say which
