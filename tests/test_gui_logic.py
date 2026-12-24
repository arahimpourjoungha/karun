"""The GUI's logic without a browser: state transitions, editable tables, analyses, the report, the command."""
from __future__ import annotations

import io
import subprocess
import sys
import zipfile

import pandas as pd
import pytest

import karun as kr
from karun.design import DesignError
from karun.gui import analyses as A
from karun.gui import editing as E
from karun.gui import report as R
from karun.gui import sources as S
from karun.gui.session import Session, capture
from karun.io.wristband import get_preset, propose_mapping, read_wristband, save_preset


@pytest.fixture(scope="module")
def demo() -> kr.Study:
    return S.simulate_demo(S.DemoOptions(n_subjects=4, n_sessions=8, staggered=True, seed=3))


@pytest.fixture
def session(demo) -> Session:
    import copy
    s = Session()
    s.set_import(copy.deepcopy(demo), source="demo", catalogue=S.DEMO_ITEMS)
    return s


# ---- capture -------------------------------------------------------------------------------------------------

def test_capture_keeps_warnings_and_classifies_refusals():
    import warnings

    def warns_then_refuses():
        warnings.warn("first", kr.KarunWarning)
        warnings.warn("first", kr.KarunWarning)
        raise DesignError("not for this design")

    out = capture(warns_then_refuses)
    assert not out.ok and out.value is None
    assert [m.text for m in out.messages] == ["first"]          # duplicates collapse
    assert out.error.kind == "refused" and out.error.text == "not for this design"
    assert capture(lambda: (_ for _ in ()).throw(kr.InsufficientDataError("few"))).error.kind == "insufficient data"
    assert capture(int, "x").error.kind == "error"


# ---- session transitions ------------------------------------------------------------------------------------

def test_stage_status_follows_the_pipeline(session):
    assert Session().status("import").state == "ready"
    assert Session().status("align").state == "locked"
    assert session.status("import").state == "done"
    assert session.status("map").state == "optional"           # in-memory demo: nothing to map
    assert session.status("align").state == "ready"
    assert session.status("design").state == "locked"           # analyses wait for the alignment
    session.run_alignment()
    assert session.status("align").state == "done"
    assert session.status("design").state == "done"
    assert session.status("analyses").state == "ready"
    session.add_result(A.run(session.study, "gtheory", {"map": "fnirs / NBack / hbo_beta/task"}, id=1))
    assert session.status("analyses").state == "done"
    assert session.status("report").state == "ready"


def test_realignment_replaces_features_and_drops_results(session):
    session.run_alignment()
    n = len(session.study.features)
    session.add_result(A.run(session.study, "gtheory", {"map": "fnirs / NBack / hbo_beta/task"}, id=1))
    out = session.run_alignment({"wristband:HRV_RMSSD": "previous_night"})
    assert out.ok
    assert len(session.study.features) <= n + len(session.study.sessions)   # not stacked on the first run
    assert len(session.base.features) < len(session.study.features)         # base keeps no aligned features
    assert session.results == []
    cov = session.alignment.coverage
    assert set(cov.loc[cov["feature"] == "HRV_RMSSD", "rule"]) == {"previous_night"}


def test_new_import_and_new_streams_reset_what_was_built_on_them(session, demo):
    session.run_alignment()
    session.add_result(A.run(session.study, "gtheory", {"map": "fnirs / NBack / hbo_beta/task"}, id=1))
    session.replace_streams(session.base.streams.iloc[:100])
    assert session.alignment is None and session.results == [] and session.mapping_confirmed
    session.set_import(demo, source="again")
    assert session.study is None and session.rules == {} and not session.mapping_confirmed


def test_study_without_streams_needs_no_alignment(demo):
    import copy
    base = copy.deepcopy(demo)
    base.streams = base.streams.iloc[:0]
    s = Session()
    s.set_import(base, source="features only")
    assert s.status("align").state == "optional"
    assert s.study is not None and s.status("design").state == "done"


def test_declared_design_is_refused_when_the_data_fall_short(session):
    session.run_alignment()
    out = session.declare_design("precision")                   # one person; the data have four
    assert not out.ok and out.error.kind == "refused"
    assert "one person" in out.error.text
    assert session.status("design").state == "attention"
    assert session.status("analyses").state == "locked"
    assert session.declare_design(None).ok
    assert session.declare_design("precisiongroup").value.declared


# ---- editable tables ----------------------------------------------------------------------------------------

@pytest.fixture
def sleep_csv(tmp_path):
    d = tmp_path / "1001" / "wristband"
    d.mkdir(parents=True)
    f = d / "sleep.csv"
    pd.DataFrame({"dateOfSleep": ["2026-01-19", "2026-01-20"], "endTime": ["2026-01-19T07:08", "2026-01-20T08:22"],
                  "minutesAsleep": [493, 585], "timeInBed": [540, 606], "efficiency": [91, 97]}).to_csv(f, index=False)
    return f


def test_mapping_edits_go_through_the_mapping_rules(sleep_csv):
    m = propose_mapping(sleep_csv, "fitbit")
    frame = E.mapping_frame(m)
    assert frame.set_index("source").loc["timeInBed", "role"] == "ignore"
    edited = frame.copy()
    edited.loc[edited["source"] == "efficiency", ["role", "measure"]] = ["ignore", ""]
    edited.loc[edited["source"] == "timeInBed", ["role", "measure"]] = ["measure", "TimeInBed"]
    new = E.apply_mapping_edits(m, edited)
    assert {e.source: e.measure for e in new.measures()} == {"minutesAsleep": "SleepMinutes", "timeInBed": "TimeInBed"}
    assert {e.source for e in m.measures()} == {"minutesAsleep", "efficiency"}      # the original is untouched
    streams = read_wristband(sleep_csv, "fitbit", mapping=new)
    assert set(streams["measure"]) == {"SleepMinutes", "TimeInBed"}
    assert set(streams["subject"]) == {"1001"}

    bad = frame.copy()
    bad.loc[bad["source"] == "timeInBed", ["role", "measure"]] = ["measure", ""]
    with pytest.raises(ValueError, match="no measure name"):
        E.apply_mapping_edits(m, bad)


def test_corrected_mappings_save_as_one_user_preset(sleep_csv, tmp_path):
    m = E.apply_mapping_edits(propose_mapping(sleep_csv, "fitbit"),
                              E.mapping_frame(propose_mapping(sleep_csv, "fitbit")).assign(
                                  role=lambda d: d["role"].where(d["source"] != "efficiency", "ignore"),
                                  measure=lambda d: d["measure"].where(d["source"] != "efficiency", "")))
    other = propose_mapping(pd.DataFrame({"dateTime": ["2026-01-19"], "bpm": [60]}), "fitbit")
    p = E.combined_preset({"sleep": m, "hr": other}, "our_band", "Our band")
    assert set(p.columns) == {"minutesAsleep", "bpm"} and not p.verified
    assert {"endTime", "dateTime"} <= set(p.time_aliases)
    save_preset(p, tmp_path / "presets")
    assert get_preset("our_band", tmp_path / "presets").columns == p.columns


def test_item_catalogue_round_trip_and_validation():
    frame = E.catalogue_frame(S.DEMO_ITEMS, ["happy", "focus_new"])
    assert frame.set_index("item").loc["focus_new", "direction"] == "unknown"
    frame.loc[frame["item"] == "focus_new", ["direction", "scale_low", "scale_high", "default_rule"]] = \
        ["higher_better", 1, 5, "same_day_mean"]
    cat = E.catalogue_from_frame(frame, S.DEMO_ITEMS)
    assert cat["focus_new"].scale == (1.0, 5.0) and cat["focus_new"].default_rule == "same_day_mean"
    assert cat["sad"].direction == "higher_worse"                       # untouched entries survive
    with pytest.raises(ValueError, match="below"):
        E.catalogue_from_frame(frame.assign(scale_low=9))
    with pytest.raises(KeyError, match="unknown alignment rule"):
        E.catalogue_from_frame(frame.assign(default_rule="sometime"))
    with pytest.raises(ValueError, match="direction"):
        E.catalogue_from_frame(frame.assign(direction="sideways"))


def test_rule_table_reports_defaults_and_returns_only_overrides(demo):
    frame = E.rule_frame(demo, S.DEMO_ITEMS)
    row = frame.set_index("measure").loc["stressed"]
    assert row["default_rule"] == "nearest" == row["rule"]
    assert E.rules_from_frame(frame) == {}
    hrv = frame.set_index("measure").loc["HRV_RMSSD"]
    assert hrv["default_rule"] == "previous_night"          # nightly summary: the data-aware default
    frame.loc[frame["measure"] == "HRV_RMSSD", "rule"] = "last"
    assert E.rules_from_frame(frame) == {"wristband:HRV_RMSSD": "last"}
    with pytest.raises(KeyError):
        E.rules_from_frame(frame.assign(rule="whenever"))


# ---- files ----------------------------------------------------------------------------------------------------

def test_uploads_land_in_the_folder_layout_and_group_by_header(tmp_path):
    hr = pd.DataFrame({"dateTime": ["1/24/2026 12:00:00 AM"], "bpm": [60]}).to_csv(index=False).encode()
    steps = pd.DataFrame({"dateTime": ["1/24/2026 12:00:00 AM"], "steps": [3]}).to_csv(index=False).encode()
    inv = S.save_uploads(tmp_path, {"wristband": [("1001_hr.csv", hr), ("1002_hr.csv", hr), ("1001_steps.csv", steps)],
                                    "participants": [("p.csv", b"subject,group\n1001,a\n1002,b\n")]})
    assert inv.participants == tmp_path / "participants.csv" and len(inv.wristband) == 3
    groups = S.wristband_groups(inv.wristband)
    assert sorted(len(v) for v in groups.values()) == [1, 2]
    read = S.read_streams(inv, S.propose_mappings(inv, "fitbit"), catalogue=None, preset="fitbit")
    assert set(read.streams["subject"]) == {"1001", "1002"}
    assert set(read.streams["measure"]) == {"HeartRate", "Steps"}
    with pytest.raises(ValueError, match="No session time base"):
        S.build_base(inv)


def test_demo_exports_read_back_through_the_mapper(tmp_path):
    base, inv = S.demo_exports(S.DemoOptions(n_subjects=2, n_sessions=4, seed=1), tmp_path)
    assert len(base.streams) == 0 and inv.wristband and inv.ema and not inv.fnirs
    read = S.read_streams(inv, S.propose_mappings(inv, S.DEMO_PRESET), catalogue=S.DEMO_ITEMS, preset=S.DEMO_PRESET)
    assert {"HeartRate", "Steps", "SleepMinutes", "HRV_RMSSD", "happy", "tired"} <= set(read.streams["measure"])
    assert (read.log["status"] == "ok").all()


def test_blocked_demo_switches_everyone_at_once():
    cfg = S.demo_config(S.DemoOptions(n_subjects=3, n_sessions=8, staggered=False))
    assert cfg.design.stagger is None and cfg.design.n_baseline == 4


# ---- analyses -------------------------------------------------------------------------------------------------

def test_every_analysis_runs_on_the_demo(session):
    session.run_alignment()
    st = session.study
    feats = A.feature_choices(st)
    dl = feats[A.pick(feats, "/dlPFC")]
    params = {
        "reliability": {"map": "fnirs / NBack / hbo_beta/task", "n_iter": 30, "seed": 0},
        "fingerprint": {"map": "fnirs / NBack / hbo_beta/task", "n_perm": 50, "seed": 0},
        "gtheory": {"map": "fnirs / NBack / hbo_beta/task"},
        "change": {"feature": dl, "n_perm": 50, "time": "order", "seed": 0},
        "growth": {"feature": dl, "shape": "linear", "time": "order"},
        "coupling": {"y": dl, "x": "ema:happy", "adjust_order": False},
        "lagged": {"x": "ema:happy", "y": dl, "max_lag": 2, "time": "order"},
        "intervention": {"measures": [dl], "n_boot": 50, "n_perm": 50, "seed": 0},
        "var": {"variables": ["ema:happy", "ema:sad"], "source": "daily streams", "lag": 1, "standardise": True,
                "detrend": False, "min_pairs": 10},
    }
    assert set(params) == set(A.SPECS)
    for key, p in params.items():
        r = A.run(st, key, p, id=1)
        assert r.ok, (key, r.error)
        assert r.tables and r.figures and r.figures[0][:4] == b"\x89PNG", key
    coupled = A.run(st, "coupling", params["coupling"])
    assert any("withheld" in m.text for m in coupled.messages)          # four people: no between-person effect


def test_refusals_come_back_as_results_in_the_packages_words(demo):
    import copy
    one = copy.deepcopy(demo)
    keep = one.sessions["subject"] == "1001"
    one.sessions, one.participants = one.sessions[keep], one.participants[one.participants["subject"] == "1001"]
    one.features = one.features[one.features["subject"] == "1001"]
    one.maps = {k: [m for m in v if m.subject == "1001"] for k, v in one.maps.items()}
    assert not A.gate(one, "fingerprint")[0].ok
    r = A.run(one, "fingerprint", {"map": "fnirs / NBack / hbo_beta/task", "n_perm": 50, "seed": 0})
    assert not r.ok and r.error.kind == "refused" and r.error.category == "DesignError"
    assert r.error.text == A.gate(one, "fingerprint")[0].reason


def test_choices_and_labels():
    assert A.map_key(A.map_label(("fnirs", "NBack", "hbo_beta/task"))) == ("fnirs", "NBack", "hbo_beta/task")
    with pytest.raises(ValueError):
        A.map_key("fnirs / NBack")
    opts = ["ema:happy", "fnirs:x/dlPFC", "fnirs:y"]
    assert A.pick(opts, "/dlPFC") == 1 and A.pick(opts, "missing") == 0
    assert A.pick(opts, "ema:", "fnirs", exclude=("ema:happy",)) == 1


# ---- report -------------------------------------------------------------------------------------------------

def test_report_records_pipeline_results_and_refusals(session):
    session.run_alignment()
    session.add_result(A.run(session.study, "gtheory", {"map": "fnirs / NBack / hbo_beta/task"}, id=1))
    session.add_result(A.run(session.study, "reliability", {"map": "no / such / map", "n_iter": 10, "seed": 0}, id=2))
    html = R.build_html(session, coverage_png=b"\x89PNG fake")
    for text in ("1. Data", "3. Alignment", "Why values are missing", "4. Design", "Available analyses",
                 "G-theory", "R_c (within-person change)", "data:image/png;base64", "HRV_RMSSD", "KeyError"):
        assert text in html, text
    assert "AlignmentWarning" in html                                  # the HRV window warning, verbatim
    assert html.count("<img") == 1 + 1                                 # coverage + the G-theory figure
    names = zipfile.ZipFile(io.BytesIO(R.build_zip(session))).namelist()
    assert "pipeline/alignment_coverage.csv" in names and "pipeline/available_analyses.csv" in names
    assert "analyses/01_gtheory_variance_components.csv" in names
    assert "analyses/02_reliability_messages.txt" in names
    cov = pd.read_csv(io.BytesIO(zipfile.ZipFile(io.BytesIO(R.build_zip(session))).read(
        "pipeline/alignment_missing_reasons.csv")))
    assert set(cov.columns) == {"modality", "feature", "reason", "sessions"}


def test_report_of_an_empty_session_still_builds():
    html = R.build_html(Session())
    assert "Nothing was imported" in html and "No analyses were run" in html
    assert zipfile.ZipFile(io.BytesIO(R.build_zip(Session()))).namelist() == []


# ---- command and imports ------------------------------------------------------------------------------------

def test_cli_version_help_and_gui(monkeypatch, capsys):
    from karun import cli
    with pytest.raises(SystemExit) as e:
        cli.main(["--version"])
    assert e.value.code == 0 and kr.__version__ in capsys.readouterr().out
    assert cli.main([]) == 0 and "gui" in capsys.readouterr().out
    seen = {}
    monkeypatch.setattr("karun.gui.launch", lambda args: seen.setdefault("args", list(args)) and 0)
    cli.main(["gui", "--port", "8765", "--headless", "--theme.base", "dark"])
    assert seen["args"] == ["--theme.base", "dark", "--server.port", "8765", "--server.headless", "true"]


def test_importing_the_package_and_gui_logic_does_not_import_streamlit():
    code = ("import sys, karun, karun.cli, karun.gui, karun.gui.analyses, "
            "karun.gui.report, karun.gui.sources; print('streamlit' in sys.modules)")
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          check=True).stdout.strip() == "False"


def test_pooled_reliability_carries_its_independence_caveat(session):
    session.run_alignment()
    r = A.run(session.study, "gtheory", {"map": "fnirs / NBack / hbo_beta/task"}, id=1)
    text = " ".join(m.text for m in r.messages)
    assert "assumes residuals independent across elements" in text
    assert "session artefacts" in text and "can still be inflated" in text


def test_launch_is_private_by_default_and_overridable():
    from karun.gui import streamlit_args
    args = streamlit_args(["--server.port", "8600"])
    assert args[args.index("--server.address") + 1] == "localhost"
    assert args[args.index("--browser.gatherUsageStats") + 1] == "false"
    mine = streamlit_args(["--server.address", "0.0.0.0"])
    assert mine.count("--server.address") == 1 and "0.0.0.0" in mine


def test_intervention_summary_does_not_claim_absence_of_confounding(session):
    session.run_alignment()
    dl = "fnirs:hbo_beta/task/dlPFC"
    r = A.run(session.study, "intervention", {"measures": [dl], "n_boot": 50, "n_perm": 50, "seed": 0}, id=1)
    assert r.error is None, r.error
    text = " ".join(r.summary)
    assert "confounded:" not in text
    assert "not absence of confounding" in text
