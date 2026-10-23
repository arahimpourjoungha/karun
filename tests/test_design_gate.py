import warnings

import numpy as np
import pandas as pd
import pytest

from helpers_longitudinal import feature_study, map_study, sessions_table
from precisionwear import Study
from precisionwear.design import (CATALOGUE, DataShape, DesignError, DesignOverrideWarning, Requirement,
                                  available, check, infer_design, register, require, shape_of)


def _study(n_subj, n_sess, groups=None):
    rng = np.random.default_rng(0)
    return feature_study({"mood": rng.normal(size=(n_subj, n_sess))}, groups=groups)


@pytest.mark.parametrize("n_subj, n_sess, groups, expected", [
    (1, 1, None, "session"),
    (1, 2, None, "session"),
    (1, 12, None, "precision"),
    (4, 12, None, "precisiongroup"),
    (20, 1, None, "group"),
    (20, 2, None, "group"),
    (4, 12, ["patient", "patient", "ctrl", "ctrl"], "casecontrol"),
    # one person in an arm is not a case-control design: no within-arm variance
    (3, 12, ["patient", "patient", "ctrl"], "precisiongroup"),
])
def test_infers_the_five_designs(n_subj, n_sess, groups, expected):
    assert infer_design(_study(n_subj, n_sess, groups)).id == expected


def test_thin_arm_is_explained():
    inf = infer_design(_study(3, 12, ["patient", "patient", "ctrl"]))
    assert any("case-control needs" in n for n in inf.notes)


def test_shape_from_maps_only_study():
    st = map_study(np.random.default_rng(0), 2, 5, 6)
    st.sessions = st.sessions.iloc[0:0]
    sh = shape_of(st)
    assert sh.n_subjects == 2 and (sh.sessions == 5).all()
    assert sh.ordered.all()                     # numeric session labels give the order


def test_ties_in_start_time_are_not_an_order():
    s = pd.DataFrame({"subject": "a", "session": ["x", "y", "z", "w"]})   # no start, text labels
    st = Study(sessions=s)
    assert not shape_of(st).ordered.any()
    c = check(st, "iv_metrics")
    assert not c and "time order" in c.reason


def test_declared_design_is_honoured_or_refused():
    st = _study(4, 12, ["a", "a", "b", "b"])
    st.meta["design"] = "precisiongroup"
    assert infer_design(st).id == "precisiongroup" and infer_design(st).declared
    st.meta["design"] = "precision"
    with pytest.raises(DesignError, match="one person"):
        infer_design(st)
    st.meta["design"] = "nonsense"
    with pytest.raises(DesignError, match="Unknown design"):
        infer_design(st)


def test_fingerprint_refused_for_one_person_with_reason():
    c = check(_study(1, 12), "fingerprint")
    assert not c.ok and c.design == "precision"
    assert "precisiongroup" in c.reason and "casecontrol" in c.reason


def test_minimum_subjects_counts_only_eligible_people():
    # 3 people, but only 2 have the 2 sessions ICC needs per person... ICC needs 3 such people
    rng = np.random.default_rng(1)
    V = rng.normal(size=(3, 6))
    st = feature_study({"mood": V}, drop={"s03": [2, 3, 4, 5, 6]})
    c = check(st, "icc_curve")
    assert not c.ok and "2 of 3 qualify" in c.reason
    c = check(st, "fingerprint")
    assert c.ok and c.skipped == ("s03",) and "s03" in c.reason


def test_require_raises_or_warns_with_override():
    st = _study(1, 12)
    with pytest.raises(DesignError):
        require(st, "growth_curve")
    with pytest.warns(DesignOverrideWarning, match="overridden"):
        assert not require(st, "growth_curve", override=True).ok


def test_available_lists_everything_with_reasons():
    tab = available(_study(1, 12))
    assert set(tab["analysis"]) == set(CATALOGUE)
    ok = set(tab.loc[tab.ok, "analysis"])
    assert {"reliability_curve", "gtheory", "change_detection", "coupling", "lagged_coupling"} <= ok
    assert not ok & {"fingerprint", "icc_curve", "growth_curve", "growth_random_slope", "state_trait",
                     "coupling_between", "reliability_null"}
    assert tab["reason"].str.len().gt(0).all()
    group = available(_study(20, 1))
    assert not group["ok"].any()                    # nothing here is defined for one session each


def test_arms_requirement():
    st = _study(4, 12, ["a", "a", "b", "b"])
    assert check(st, "growth_by_arm").ok
    st2 = _study(4, 12)
    assert not check(st2, "growth_by_arm").ok        # precisiongroup: no arms


def test_phase_requirement():
    phases = ["off"] * 6 + ["on"] * 6
    rng = np.random.default_rng(0)
    st = feature_study({"x": rng.normal(size=(2, 12)), "y": rng.normal(size=(2, 12))}, phases=phases)
    assert check(st, "phase_moderation").ok
    assert not check(_study(2, 12), "phase_moderation").ok


def test_register_validates():
    with pytest.raises(ValueError, match="already registered"):
        register(Requirement("fingerprint", frozenset({"precision"}), 1, 1, "dup"))
    with pytest.raises(ValueError, match="unknown design"):
        register(Requirement("new_thing", frozenset({"cohort"}), 1, 1, "x"))
    with pytest.raises(KeyError, match="No analysis"):
        check(_study(1, 12), "not_an_analysis")


def test_shape_from_table_is_what_the_gate_counts():
    T = sessions_table(3, 5)
    sh = DataShape.from_table(T.assign(arm=""))
    assert sh.n_subjects == 3 and sh.ordered.all()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert check(_study(3, 5), "rm_correlation", shape=sh).ok


def test_two_session_test_retest_supports_fingerprint_and_icc():
    """A conventional test-retest study (classed `group`) gets the analyses that need only repetition."""
    from precisionwear.design import check
    two = _study(6, 2)
    assert infer_design(two).id == "group"
    assert check(two, "fingerprint") and check(two, "icc_curve")
    assert not check(two, "gtheory") and not check(two, "coupling")
    one = _study(6, 1)
    assert not check(one, "fingerprint") and not check(one, "icc_curve")
