"""Early response against pseudo-switches inside the baseline."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from helpers_intervention import make_study  # noqa: E402

from precisionwear.intervention import early_response  # noqa: E402


def test_planted_early_rise_exceeds_pseudo_switches():
    effect = np.r_[np.full(15, 2.0), np.zeros(45)]
    st = make_study(n_sessions=20, switch=14, n_features=60, effect=effect, rng=0)
    R = early_response(st, windows=(1, 2))
    S = R.summary.set_index("window")
    assert S.loc[2, "n_rise_p"] >= 10 > S.loc[2, "pseudo_max"]
    assert S.loc[2, "p_vs_pseudo"] == pytest.approx(1 / (S.loc[2, "n_pseudo"] + 1))
    assert S.loc[2, "n_pseudo"] == 14 - 3 - 2 + 1
    hit = R.features[(R.features.window == 2) & (R.features.measure < "f15")]
    assert hit.glass_early.mean() == pytest.approx(2.0, abs=0.6)
    assert hit.glass_later.mean() == pytest.approx(2.0, abs=0.5)        # the response persists
    assert (hit.q < 0.05).mean() > 0.3


def test_feature_test_and_pseudo_switch_comparison_are_calibrated_under_no_effect():
    st = make_study(n_subjects=40, n_sessions=14, switch=10, n_features=40, rng=1)
    R = early_response(st, windows=(1, 2))
    assert 0.04 < (R.features.p < 0.05).mean() < 0.06
    S = R.summary[R.summary.window == 2]                                # 6 pseudo-switches per person
    beats_all = (S.p_vs_pseudo <= 1 / 7).mean()                         # 1/7 expected by chance, less with ties
    assert beats_all < 1 / 7 + 0.1


def test_decrease_direction_and_refusal():
    st = make_study(n_sessions=16, switch=10, n_features=10, effect=-2.0, rng=2)
    down = early_response(st, windows=(2,), direction="decrease").summary
    up = early_response(st, windows=(2,)).summary
    assert down.n_rise_p.iloc[0] > 5 and up.n_rise_p.iloc[0] == 0
    with pytest.raises(ValueError, match="baseline sessions"):
        early_response(make_study(n_sessions=6, switch=2, rng=0))
