"""CONSORT-style study flow: counts at each stage, QC rules, per-participant usable sessions."""
import numpy as np
import pandas as pd
import pytest

from helpers_intervention import make_study
from precisionwear.design import study_flow


@pytest.fixture
def study():
    st = make_study(n_subjects=4, n_sessions=10, switch=4, n_features=1, rng=0)
    st.participants = pd.DataFrame({"subject": ["s01", "s02", "s03", "s04", "s05"],
                                    "group": ["a", "a", "b", "b", "b"]})       # s05 enrolled, never seen
    st.features = st.features[~((st.features.subject == "s01") & (st.features.session == "2"))]
    q = st.features.assign(measure="usable_fraction", value=np.where(st.features.session == "9", 0.2, 0.9))
    return st.add_features(q)


def test_counts_follow_sessions_from_enrolment_to_usable(study):
    fl = study_flow(study, qc={"fnirs": ("usable_fraction", 0.5)})
    T = fl.table.set_index("stage")
    assert T.loc["enrolled", "participants"] == 5 and T.loc["enrolled", "sessions"] == 40
    alloc = fl.table[fl.table.stage == "allocated"].set_index("arm")["participants"]
    assert alloc.to_dict() == {"a": 2, "b": 3}
    rec = fl.table[fl.table.stage == "recorded"]["sessions"].sum()
    use = fl.table[fl.table.stage == "usable"]["sessions"].sum()
    assert rec == 39 and use == 35                                   # 1 not recorded, 4 failed QC (session 9)
    assert set(fl.sessions.loc[~fl.sessions.usable & fl.sessions.recorded, "reason"]) == {"usable_fraction < 0.5"}


def test_per_participant_table_has_usable_counts_by_phase(study):
    fl = study_flow(study, qc={"fnirs": ("usable_fraction", 0.5)})
    P = fl.per_participant.set_index("subject")
    assert P.loc["s01", "fnirs_baseline"] == 3 and P.loc["s01", "fnirs_treatment"] == 5
    assert P.loc["s05", "scheduled"] == 0 and P.loc["s05", "fnirs_baseline"] == 0


def test_qc_table_and_analysis_inclusion(study):
    qc = pd.DataFrame({"subject": "s02", "session": [str(i) for i in range(1, 11)], "modality": "fnirs",
                       "usable": False, "reason": "motion"})
    fl = study_flow(study, qc=qc, analyses={"coupling": "fnirs", "growth_curve": None})
    assert fl.per_participant.set_index("subject").loc["s02", ["fnirs_baseline", "fnirs_treatment"]].sum() == 0
    a = fl.analyses.set_index("analysis")
    assert a.loc["coupling", "participants"] == 3 and a.loc["coupling", "ok"]
    assert "analysed: coupling" in set(fl.table.stage)
    fig = fl.plot()
    assert len(fig.axes) == 1


def test_callable_qc_rule(study):
    fl = study_flow(study, qc={"fnirs": lambda q: q["session"].iloc[0] != "1"})
    assert fl.table[fl.table.stage == "usable"]["sessions"].sum() == 35
