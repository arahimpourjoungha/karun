import numpy as np
import pytest

from helpers_longitudinal import feature_study
from precisionwear.design import DesignError, DesignOverrideWarning
from precisionwear.longitudinal import growth_curve


def _growth(rng, n_subj, n_sess, slope, slope_sd, *, arm_shift=None, curve=0.0):
    t = np.arange(n_sess)
    b1 = slope + rng.normal(0, slope_sd, (n_subj, 1))
    if arm_shift is not None:
        b1 = b1 + arm_shift[:, None]
    return (rng.normal(0, 1, (n_subj, 1)) + b1 * t + curve * (t - t.mean()) ** 2
            + rng.normal(0, 0.5, (n_subj, n_sess)))


def test_recovers_mean_slope_and_slope_variance():
    rng = np.random.default_rng(0)
    est, var = [], []
    for _ in range(4):
        st = feature_study({"pain": _growth(rng, 12, 10, 0.3, 0.2)})
        g = growth_curve(st, "pain")
        row = g.table.iloc[0]
        assert row["random_slope"]
        est.append(row["slope"])
        var.append(row["slope_var"])
    assert np.mean(est) == pytest.approx(0.3, abs=0.06)
    assert np.mean(var) == pytest.approx(0.04, abs=0.025)
    assert len(g.per_subject) == 12


def test_few_people_fall_back_to_random_intercept():
    st = feature_study({"pain": _growth(np.random.default_rng(1), 5, 10, 0.3, 0.2)})
    g = growth_curve(st, "pain")
    assert not g.table["random_slope"].iloc[0] and np.isnan(g.table["slope_var"].iloc[0])
    assert "random intercept only" in g.note
    with pytest.raises(DesignError, match="growth_random_slope needs 8"):
        growth_curve(st, "pain", random_slope=True)
    with pytest.warns(DesignOverrideWarning):
        g = growth_curve(st, "pain", random_slope=True, override=True)
    assert np.isfinite(g.table["slope_var"].iloc[0])


@pytest.mark.parametrize("n_subj", [1, 2])
def test_refused_when_unidentified(n_subj):
    st = feature_study({"pain": _growth(np.random.default_rng(2), n_subj, 15, 0.3, 0.2)})
    with pytest.raises(DesignError, match="growth_curve"):
        growth_curve(st, "pain")


def test_arm_difference_and_the_slope_is_the_slope():
    rng = np.random.default_rng(3)
    shift = np.r_[np.zeros(6), np.full(6, 0.4)]
    st = feature_study({"pain": _growth(rng, 12, 10, 0.1, 0.05, arm_shift=shift, curve=0.02)},
                       groups=["ctrl"] * 6 + ["case"] * 6)
    g = growth_curve(st, "pain", by_arm=True, shape="quadratic")
    # reference arm is 'case' (sorted first): its slope is 0.5, the other arm's 0.4 lower
    assert g.table["slope"].iloc[0] == pytest.approx(0.5, abs=0.06)
    a = g.arms.iloc[0]
    assert (a["reference"], a["arm"]) == ("case", "ctrl")
    assert a["slope_difference"] == pytest.approx(-0.4, abs=0.08) and a["p"] < 0.001


def test_by_arm_needs_arms():
    st = feature_study({"pain": _growth(np.random.default_rng(4), 12, 10, 0.1, 0.05)})
    with pytest.raises(DesignError, match="growth_by_arm"):
        growth_curve(st, "pain", by_arm=True)
