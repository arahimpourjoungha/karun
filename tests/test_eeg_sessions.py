"""EEG into a Study, and the head-geometry fingerprinting demonstration."""
import warnings

import numpy as np
import pandas as pd
import pytest
from wnirs.analysis import SessionMeasure, gtheory, reliability

from precisionwear import Study
from precisionwear.eeg import (BANDS, MEASURES, SkippedRecordingWarning, VolumeConductionWarning, connectivity_maps,
                               eeg_study)
from helpers_eeg import CAP12, cohort

PP = dict(mains=None, min_clean_seconds=0)
VULNERABLE = [m for m, d in MEASURES.items() if not d.robust]
ROBUST = [m for m, d in MEASURES.items() if d.robust]


def _study(recs, measures):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", VolumeConductionWarning)
        return eeg_study(recs, measures=measures, preprocess_kw=PP)


def _accuracy(study, measure):
    fp = reliability(study.session_measures("eeg", "rest", f"{measure}_alpha"), analyses=["fingerprint"],
                     n_perm=500, rng=0).fingerprint
    return fp.id_accuracy, fp.chance, fp.pval


@pytest.fixture(scope="module")
def heads_only():
    """8 people x 4 sessions with identical brain statistics and no true coupling; only heads differ."""
    return _study(cohort(rng=0), list(MEASURES))


def test_study_layout(heads_only):
    st = heads_only
    assert isinstance(st, Study) and st.subjects == [f"S{s:02d}" for s in range(8)]
    assert len(st.sessions) == 32 and st.sessions.order.tolist()[:4] == [1.0, 2.0, 3.0, 4.0]
    assert set(st.maps) == ({("eeg", "rest", f"{m}_alpha") for m in MEASURES}
                            | {("eeg", "rest", f"{b}_log_abs") for b in BANDS})
    first = st.maps[("eeg", "rest", "alpha_log_abs")][0]
    f = st.features.set_index(["subject", "session", "measure"])["value"]
    per_channel = f.loc[[(first.subject, first.session, f"alpha_abs_{c}") for c in CAP12]].to_numpy()
    assert first.measure.shape == (12,) and np.allclose(10 ** first.measure, per_channel)
    sm = st.maps[("eeg", "rest", "wpli_alpha")][0]
    assert isinstance(sm, SessionMeasure) and sm.measure.shape == (12, 12)
    W = st.wide(modalities=["eeg"])
    for col in ("eeg:alpha_rel", "eeg:paf", "eeg:faa", "eeg:aperiodic_exponent", "eeg:alpha_rel_O1"):
        assert col in W and W[col].notna().all(), col
    assert W["eeg:paf"].between(9, 11).all()                # planted 9-11 Hz alpha


def test_head_geometry_alone_inflates_fingerprinting_for_zero_lag_measures(heads_only):
    """The key demonstration: identical brains, different heads.

    Zero-lag measures identify people far above chance -- from the leadfield.
    Robust measures stay at chance, which is the correct answer here.
    """
    acc = {m: _accuracy(heads_only, m) for m in MEASURES}
    chance = acc["wpli"][1]
    assert chance == pytest.approx(3 / 31)
    for m in VULNERABLE:
        a, _, p = acc[m]
        assert a > 0.6 and p < 0.01, (m, acc[m])
    for m in ROBUST:
        a, _, p = acc[m]
        assert a < 0.3 and p > 0.01, (m, acc[m])


def test_robust_measures_still_fingerprint_real_individual_coupling():
    """Positive control: one shared head, but each person has their own lagged coupling."""
    st = _study(cohort(rng=1, same_head=True, coupling_per_subject=True), ROBUST)
    for m in ROBUST:
        a, _, p = _accuracy(st, m)
        assert a > 0.7 and p < 0.01, (m, a)


def test_wnirs_gtheory_runs_on_eeg_maps(heads_only):
    g = gtheory(heads_only.session_measures("eeg", "rest", "coh_alpha"))[0]
    assert g.n_subjects == 8 and g.n_sessions == 32
    # geometry is a stable person x edge pattern: it lands in personChannel, not in change
    assert g.var["personChannel"] > g.var["personSession"]


def test_vulnerable_measure_warns_and_short_recording_is_skipped():
    recs = cohort(n_subjects=2, n_sessions=2, duration=40, rng=2)
    short = recs[0].replace(data=recs[0].data[:640], session="9")
    with pytest.warns(VolumeConductionWarning):
        connectivity_maps(recs[:1], "coh", preprocess_kw=PP)
    with pytest.warns(SkippedRecordingWarning, match="S00 session 9"):
        st = eeg_study(recs + [short], measures=["wpli"], preprocess_kw=PP)
    assert len(st.maps[("eeg", "rest", "wpli_alpha")]) == 4
    with pytest.raises(ValueError, match="subject and a session"):
        eeg_study([recs[0].replace(subject="")], preprocess_kw=PP)


def test_adds_to_existing_study():
    base = Study(features=pd.DataFrame(
        {"subject": ["S00"], "session": ["1"], "modality": ["ema"], "measure": ["mood"], "value": [3.0]}))
    st = eeg_study(cohort(n_subjects=1, n_sessions=2, duration=40, rng=3), measures=["wpli"], preprocess_kw=PP,
                   study=base)
    assert set(st.features.modality) == {"ema", "eeg"}
    assert np.isfinite(st.wide().loc[0, "ema:mood"])
