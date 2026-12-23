"""The browser app driven headlessly through the simulator path, stage by stage."""
from __future__ import annotations

import io
import zipfile

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from karun.gui import APP  # noqa: E402

TIMEOUT = 60


def plain(elements) -> str:
    """The text of message elements with streamlit's markdown escapes removed."""
    return "\n".join(str(e.value).replace("\\", "") for e in elements)


def fresh(**demo) -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=TIMEOUT)
    at.run()
    assert not at.exception
    at.number_input(key="demo_subjects").set_value(demo.get("subjects", 6))
    at.number_input(key="demo_sessions").set_value(demo.get("sessions", 10))
    at.radio(key="demo_design").set_value(demo.get("design", "staggered"))
    if demo.get("exports"):
        at.checkbox(key="demo_exports").check()
    return at


def click(at: AppTest, key: str) -> AppTest:
    at.button(key=key).click().run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def rail(at: AppTest) -> list[str]:
    return list(at.sidebar.radio(key="stage").options)


def run_analysis(at: AppTest, key: str) -> AppTest:
    at.selectbox(key="analysis").set_value(key).run()
    return click(at, "run_analysis")


def test_demo_with_exports_runs_from_import_to_report():
    at = fresh(exports=True)
    assert rail(at)[1].startswith("◌")                                 # locked before anything is imported
    click(at, "load_demo")
    sess = at.session_state["pw"]
    assert len(sess.base.subjects) == 6 and sess.mappings
    assert rail(at)[0].startswith("✓") and rail(at)[1].startswith("○")
    assert "ReaderWarning" in plain(at.warning)                         # 99 codes removed, said out loud

    click(at, "next_import")
    assert at.session_state["stage"] == "map"
    click(at, "apply_mapping")
    assert at.session_state["pw"].mapping_confirmed

    click(at, "next_map")
    click(at, "run_align")
    sess = at.session_state["pw"]
    assert sess.alignment is not None
    warnings = plain(at.warning)
    assert "AlignmentWarning" in warnings and "HRV_RMSSD" in warnings  # nightly HRV under a pre-session window
    assert any("Coverage" in h.value for h in at.subheader)
    assert any("Why values are missing" in h.value for h in at.subheader)

    click(at, "next_align")
    assert "casecontrol" in plain(at.success)
    avail = sess.available()
    assert not avail.set_index("analysis").loc["coupling_between", "ok"]

    click(at, "next_design")
    run_analysis(at, "gtheory")
    run_analysis(at, "coupling")
    assert "withheld" in plain(at.warning)                              # six people: no between-person effect
    sess = at.session_state["pw"]
    assert [r.analysis for r in sess.results] == ["gtheory", "coupling"] and all(r.ok for r in sess.results)
    assert len(at.get("image")) >= 2                                   # a figure for each result

    click(at, "next_analyses")
    click(at, "build_report")
    html, archive = at.session_state["report"]
    assert "G-theory" in html and "Within/between coupling" in html and "Coverage" in html
    names = zipfile.ZipFile(io.BytesIO(archive)).namelist()
    assert "pipeline/alignment_coverage.csv" in names
    assert any(n.startswith("analyses/02_coupling") for n in names)
    assert all(s.startswith("✓") for s in rail(at))


def test_blocked_demo_shows_the_time_confound_and_the_refusal():
    at = fresh(subjects=4, sessions=8, design="blocked")
    click(at, "load_demo")
    assert rail(at)[1].startswith("–")                                  # nothing to map in memory
    at.sidebar.radio(key="stage").set_value("align").run()
    click(at, "run_align")
    at.sidebar.radio(key="stage").set_value("design").run()
    assert "TimeConfoundWarning" in plain(at.warning) or "indistinguishable from drift" in plain(at.warning)

    at.sidebar.radio(key="stage").set_value("analyses").run()
    at.selectbox(key="analysis").set_value("intervention").run()
    run_analysis(at, "intervention")
    errors = plain(at.error)
    assert "refused (UnidentifiedEffectError)" in errors                # the package's refusal, verbatim
    assert "treatment is a function of time" in errors
    assert at.session_state["pw"].results[-1].ok                         # the rest of the analysis still ran

    at.selectbox(key="analysis").set_value("growth").run()
    assert "growth_random_slope" in plain(at.warning)                    # four people: no slope variance



def test_a_stale_rail_label_is_mapped_back_to_its_stage():
    # the browser can return the label the rail showed rather than the stage id once the label's status note
    # has changed; that used to raise KeyError on the next run (seen after running a second analysis)
    import importlib.util
    spec = importlib.util.spec_from_file_location("karun_gui_app_module", APP)
    src = APP.read_text().replace("\nmain()\n", "\n")              # import the helpers without running the app
    mod = importlib.util.module_from_spec(spec)
    exec(compile(src, str(APP), "exec"), mod.__dict__)
    assert mod.stage_id("analyses") == "analyses"
    assert mod.stage_id("○  5. Analyses: choose an analysis") == "analyses"
    assert mod.stage_id("✓  3. Align: 11 features") == "align"
    assert mod.stage_id("something else") == "import"
