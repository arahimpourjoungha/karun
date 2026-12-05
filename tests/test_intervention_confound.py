"""Separating treatment from time: diagnostic, single-person checks, multilevel model."""
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from helpers_intervention import make_study  # noqa: E402

from precisionwear.intervention import (TimeConfoundWarning, UnidentifiedEffectError, design_diagnostic,  # noqa: E402
                                        multilevel_phase_effect, order_adjusted_effects, within_phase_trends)

STAGGER = [5, 7, 9, 11, 13, 6, 10, 12]


def test_diagnostic_distinguishes_blocked_staggered_interleaved():
    with pytest.warns(TimeConfoundWarning):
        blocked = design_diagnostic(make_study(n_subjects=3, switch=10, rng=0))
    assert blocked.confounded and not blocked.staggered and not blocked.interleaved
    assert blocked.per_subject.blocked.all()
    assert blocked.per_subject.r_phase_time.iloc[0] == pytest.approx(0.867, abs=1e-3)
    with pytest.warns(TimeConfoundWarning):
        days = design_diagnostic(make_study(n_subjects=2, switch=10, rng=0), time="start")
    assert (days.per_subject.switch_time == 20.0).all()          # sessions every 2 days

    with warnings.catch_warnings():
        warnings.simplefilter("error", TimeConfoundWarning)
        stag = design_diagnostic(make_study(n_subjects=4, switch=[6, 8, 10, 12], rng=0))
        abab = design_diagnostic(make_study(schedules=[np.arange(20) // 5 % 2 == 1], rng=0))
    assert stag.staggered and not stag.confounded and stag.per_subject.switch_time.nunique() == 4
    assert abab.interleaved and abab.per_subject.n_switches.iloc[0] == 3
    assert abs(abab.per_subject.r_phase_time.iloc[0]) < blocked.per_subject.r_phase_time.iloc[0]


def test_order_adjustment_removes_linear_drift_and_keeps_steps():
    st = make_study(n_sessions=24, switch=12, n_features=200, drift=0.15, rng=1)
    A = order_adjusted_effects(st)
    assert (A.difference.mean()) > 1.5                     # the naive difference is all drift
    assert 0.02 < (A.p < 0.05).mean() < 0.09               # adjusted test is calibrated under linear drift
    assert (A.vif > 3).all()                               # and says how weakly the step is identified
    stepped = order_adjusted_effects(make_study(n_sessions=24, switch=12, n_features=20, effect=2.0,
                                                drift=0.15, rng=2))
    assert stepped.estimate.mean() == pytest.approx(2.0, abs=0.3)


def test_within_phase_trend_flags_drifting_baseline():
    drifting = within_phase_trends(make_study(n_sessions=24, switch=12, n_features=30, drift=0.3, rng=3))
    flat = within_phase_trends(make_study(n_sessions=24, switch=12, n_features=200, rng=4))
    base = drifting[drifting.arm == "baseline"]
    assert base.slope.mean() == pytest.approx(0.3, abs=0.05) and (base.q < 0.05).mean() > 0.8
    assert base.extrapolated_difference.mean() == pytest.approx(0.3 * 12, abs=0.6)
    assert 0.02 < (flat.p < 0.05).mean() < 0.09


def test_multilevel_recovers_planted_effect_in_staggered_design():
    st = make_study(n_subjects=8, switch=STAGGER, n_features=6, effect=1.0, drift=0.1, curvature=1.0,
                    subject_drift_sd=0.03, rng=5)
    M = multilevel_phase_effect(st)
    assert M.estimate.mean() == pytest.approx(1.0, abs=0.2)
    assert (M.q < 0.05).all() and M.converged.all()
    assert M.effect_sd.mean() == pytest.approx(1.0, abs=0.25)


def test_multilevel_has_nominal_false_positives_under_pure_drift():
    # curved common drift plus person-specific slopes, no treatment effect
    st = make_study(n_subjects=6, n_sessions=16, switch=[4, 6, 8, 10, 12, 7], n_features=150, drift=0.1,
                    curvature=1.0, subject_drift_sd=0.05, rng=6)
    M = multilevel_phase_effect(st)
    assert abs(M.estimate.mean()) < 0.1
    assert 0.015 < (M.p < 0.05).mean() < 0.1


def test_multilevel_refuses_when_unidentified():
    with pytest.raises(UnidentifiedEffectError, match="same time"):
        multilevel_phase_effect(make_study(n_subjects=4, switch=10, rng=0))
    with pytest.raises(UnidentifiedEffectError, match="2\\+ subjects"):
        multilevel_phase_effect(make_study(n_subjects=1, switch=10, rng=0))
    with pytest.warns(TimeConfoundWarning, match="linear"):
        M = multilevel_phase_effect(make_study(n_subjects=4, switch=10, n_features=2, rng=0), time_model="linear")
    assert M.estimate.notna().all()


def test_concurrent_control_arm_identifies_the_time_course():
    """Everyone treated switches at the same session, but an untreated arm observed over the same
    sessions gives the time course: the free-time-course model must run and recover the effect."""
    import numpy as np
    from helpers_intervention import make_study
    from precisionwear.intervention import design_diagnostic, multilevel_phase_effect
    n_sess = 20
    masks = [np.arange(n_sess) >= 10] * 6 + [np.zeros(n_sess, bool)] * 6     # 6 treated together, 6 controls
    st = make_study(n_subjects=12, n_sessions=n_sess, schedules=masks, n_features=1, effect=1.0,
                    drift=0.05, curvature=1.5, noise=0.6, rng=4)
    d = design_diagnostic(st, warn=False)
    assert not d.confounded and "control" in d.message
    r = multilevel_phase_effect(st, time_model="period").iloc[0]
    assert abs(r["estimate"] - 1.0) < 0.3 and r["p"] < 0.01


def test_blocked_without_controls_is_still_refused():
    import pytest
    from helpers_intervention import make_study
    from precisionwear.intervention import multilevel_phase_effect
    from precisionwear.intervention._common import UnidentifiedEffectError
    st = make_study(n_subjects=6, n_sessions=20, switch=10, n_features=1, effect=1.0, rng=5)
    with pytest.raises(UnidentifiedEffectError):
        multilevel_phase_effect(st, time_model="period")
