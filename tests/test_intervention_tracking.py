"""Cross-validated responsive features, their time course, and brain-behaviour lags."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from helpers_intervention import add_step_series, make_study  # noqa: E402

from precisionwear.intervention import response_lags, responsive_features, track_features  # noqa: E402

EFFECT = np.r_[np.full(6, 1.5), np.zeros(24)]


def test_selection_on_one_half_replicates_on_the_other():
    st = make_study(n_sessions=24, switch=10, n_features=30, effect=EFFECT, rng=0)
    R = responsive_features(st, threshold=0.8)
    assert len(R.cv) == 2
    assert R.cv.n_selected.between(5, 10).all()
    assert R.cv.d_heldout.between(0.8, 1.8).all()          # planted 1.5, diluted by any false picks
    assert (R.cv.p_heldout < 0.01).all() and (R.cv.sign_agreement > 0.6).all()
    assert set(R.selected.measure) >= {f"f{i:02d}" for i in range(6)}


def test_held_out_test_is_calibrated_when_nothing_responds():
    st = make_study(n_subjects=100, n_sessions=20, switch=10, n_features=30, rng=1)
    cv = responsive_features(st, threshold=0.5).cv.dropna(subset=["p_heldout"])
    assert len(cv) > 150
    assert 0.02 < (cv.p_heldout < 0.05).mean() < 0.09
    assert abs(cv.d_heldout.mean()) < 0.06


def test_threshold_must_have_a_direction():
    with pytest.raises(ValueError, match="non-zero"):
        responsive_features(make_study(rng=0), threshold=0)


def test_tracked_set_and_behaviour_lag_recovered():
    st = make_study(n_subjects=2, n_sessions=24, switch=10, n_features=30, effect=EFFECT, rng=2)
    add_step_series(st, modality="behaviour", measure="accuracy", step_order={"s01": 14, "s02": 16}, size=2.5,
                    noise=0.5, rng=3)
    sel = responsive_features(st, threshold=0.8, modalities=["fnirs"]).selected
    track = track_features(st, sel)
    assert len(track) == 48 and track.value.notna().all()
    on = track.groupby("treated").value.mean()
    assert on[True] - on[False] > 1.0
    L = response_lags(st, track, measures=["behaviour:accuracy"], n_perm=300, rng=0).set_index(["subject", "series"])
    assert L.loc[("s01", "reference"), "step_time"] == 11 and L.loc[("s01", "reference"), "lag_to_switch"] == 0
    assert L.loc[("s01", "behaviour:accuracy"), "lag"] == pytest.approx(3, abs=1)
    assert L.loc[("s02", "behaviour:accuracy"), "lag"] == pytest.approx(5, abs=1)
    assert (L.p_step < 0.01).all() and (L.model == "step").all()
