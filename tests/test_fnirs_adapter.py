"""fNIRS adapter: region table, region summaries and Study maps from wnirs results with planted effects."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from wnirs.analysis import connectivity, design_matrix, fingerprint, glm
from wnirs.analysis.sessions import stack
from wnirs.io import load_layout
from wnirs.types import Conditions, Hb

from precisionwear import Study
from precisionwear.fnirs import (RecordingResult, add_recordings, assign_regions, contrast_vector, feature_name,
                                 recording_features, region_summary, region_table)

with warnings.catch_warnings():
    warnings.simplefilter("ignore")              # the montage's display-slot notice
    LAYOUT = load_layout("full")
REGIONS = assign_regions(LAYOUT)
LONG = LAYOUT["Type"].to_numpy() == 1


def test_region_table_keys_and_pairs():
    t = region_table()
    assert set(t.Region) == {"FP", "dlPFC", "vlPFC", "OFC", "PMv"}
    assert set(t.Hemisphere) == {"L", "R"}
    assert not t.duplicated(["SourceID", "DetectorID"]).any()


def test_regions_are_matched_by_pair_not_by_channel_number():
    shuffled = LAYOUT.sample(frac=1.0, random_state=0).reset_index(drop=True)
    a = assign_regions(shuffled).set_index(["S", "D"])[["Region", "Hemisphere"]]
    b = REGIONS.set_index(["S", "D"])[["Region", "Hemisphere"]]
    pd.testing.assert_frame_equal(a.sort_index(), b.sort_index())
    assert REGIONS.loc[~LONG, "Region"].isna().all()          # short channels see scalp, not cortex
    assert REGIONS.loc[LONG, "Region"].notna().sum() == 30


def test_region_summary_recovers_planted_region_means_and_abstains():
    rng = np.random.default_rng(0)
    planted = {"FP": 1.0, "dlPFC": 2.0, "vlPFC": 3.0, "OFC": 4.0, "PMv": 5.0}
    hemi = {"L": 0.0, "R": 0.5}
    v = np.array([planted.get(r, np.nan) + hemi.get(h, 0.0) if isinstance(r, str) else rng.normal()
                  for r, h in zip(REGIONS.Region, REGIONS.Hemisphere)])
    s = region_summary(v, REGIONS, min_channels=2).set_index("key")
    assert s.loc["L_dlPFC", "value"] == pytest.approx(2.0) and s.loc["R_vlPFC", "value"] == pytest.approx(3.5)
    n = REGIONS.dropna().groupby("Region").size()
    n_r = REGIONS.dropna().query("Hemisphere == 'R'").groupby("Region").size()
    assert s.loc["OFC", "value"] == pytest.approx(4.0 + 0.5 * n_r["OFC"] / n["OFC"])
    assert np.isnan(s.loc["L_PMv", "value"]) and s.loc["L_PMv", "n_usable"] == 1     # one channel is not a region
    assert s.loc["PMv", "value"] == pytest.approx(5.25)
    assert region_summary(v, REGIONS, min_channels=1).set_index("key").loc["L_PMv", "value"] == pytest.approx(5.0)

    usable = np.ones(len(v), bool)
    usable[REGIONS.index[(REGIONS.Region == "dlPFC") & (REGIONS.Hemisphere == "R")][0]] = False
    s2 = region_summary(v, REGIONS, usable=usable, min_channels=2).set_index("key")
    assert s2.loc["R_dlPFC", "n_usable"] == 1 and np.isnan(s2.loc["R_dlPFC", "value"])
    only_bilateral = region_summary(v, REGIONS, lateral=False)
    assert set(only_bilateral.hemisphere) == {"both"}


def _recording(subject: str, session: str, betas: np.ndarray, rng: np.random.Generator) -> Hb:
    """A recording whose channels respond to conditions A and B with the planted betas (2 x C)."""
    fs, dur = 5.0, 300.0
    time = np.arange(0, dur, 1 / fs)
    onsets = np.arange(20.0, dur - 40, 30.0)
    cond = Conditions(name=["A", "B"], onsets=[onsets[::2], onsets[1::2]],
                      durations=[np.full(onsets[::2].size, 10.0), np.full(onsets[1::2].size, 10.0)])
    X = design_matrix(time, cond, fs).X
    shared = rng.standard_normal(time.size)
    hbo = X[:, :2] @ betas + 0.05 * rng.standard_normal((time.size, betas.shape[1])) + 0.05 * shared[:, None]
    hbr = -0.3 * hbo + 0.02 * rng.standard_normal(hbo.shape)
    return Hb(subject=subject, task="Task", session=session, time=time, fs=fs, hbo=hbo, hbr=hbr, layout=LAYOUT,
              conditions=cond, channel_status=np.array(["ok"] * len(LAYOUT)))


def test_glm_contrasts_become_region_features_and_channel_maps():
    rng = np.random.default_rng(1)
    C = len(LAYOUT)
    effect = np.where(REGIONS.Region.eq("dlPFC"), 1.0, 0.2)          # A - B is large in dlPFC only
    betas = np.vstack([0.5 + effect, np.full(C, 0.5)])
    hb = _recording("01", "1", betas, rng)
    usable = np.ones(C, bool)
    usable[[0, 5]] = False                                            # two dlPFC channels failed QC
    rec = RecordingResult.from_glm(glm(hb, method="ols"), "1", contrasts=["A - B"],
                                   connectivity={"HbO": connectivity(hb)}, usable=usable,
                                   start=pd.Timestamp("2026-02-01 10:00"))
    v = contrast_vector(rec.contrasts["A - B"], "HbO", "Beta", C)
    np.testing.assert_allclose(v, effect, atol=0.05)

    f = recording_features(rec).set_index("measure").value
    assert f[feature_name("HbO", "Beta", "A - B", "dlPFC")] == pytest.approx(1.0, abs=0.03)
    assert f[feature_name("HbO", "Beta", "A - B", "L_vlPFC")] == pytest.approx(0.2, abs=0.03)
    assert f[feature_name("HbR", "Beta", "A - B", "dlPFC")] == pytest.approx(-0.3, abs=0.03)
    assert f["usable_fraction"] == pytest.approx((LONG.sum() - 2) / LONG.sum())
    z = connectivity(hb).Z
    assert f["hbo_mean_z/connectivity"] == pytest.approx(np.nanmean(z[np.triu_indices_from(z, 1)]))

    study = add_recordings(Study(), [rec])
    m = study.session_measures("fnirs", "Task", "hbo_beta/A-B")[0]
    in_long = np.cumsum(LONG) - 1                                     # layout index -> map position
    assert m.measure.shape == (LONG.sum(),) and np.isnan(m.measure[in_long[[0, 5]]]).all()
    assert np.isfinite(m.measure).sum() == LONG.sum() - 2
    assert m.datetime == np.datetime64("2026-02-01T10:00")
    assert study.session_measures("fnirs", "Task", "hbo_z/connectivity")[0].measure.shape == (LONG.sum(),) * 2


def test_maps_carry_person_specific_patterns_into_fingerprinting():
    rng = np.random.default_rng(2)
    C, n_sub, n_ses = len(LAYOUT), 4, 3
    recs = []
    for s in range(n_sub):
        pattern = rng.normal(0, 1, C)                                 # the person's own topography
        for k in range(n_ses):
            betas = np.vstack([pattern + 0.3 * rng.normal(0, 1, C), np.zeros(C)])
            hb = _recording(f"{s:02d}", str(k + 1), betas, rng)
            recs.append(RecordingResult.from_glm(glm(hb, method="ols"), str(k + 1), contrasts=["A - B"],
                                                 start=pd.Timestamp("2026-02-01") + pd.Timedelta(days=k)))
    study = add_recordings(Study(), recs)
    assert len(study.sessions) == n_sub * n_ses and study.sessions.order.tolist() == [1, 2, 3] * n_sub
    st = stack(study.session_measures("fnirs", "Task", "hbo_beta/A-B"))
    fp = fingerprint(st.V, st.subject, st.task, n_perm=200, rng=0)
    assert fp.id_accuracy == 1.0 and fp.mean_within > fp.mean_between + 0.5
    W = study.wide(task="Task")
    assert len(W) == n_sub * n_ses and "fnirs:hbo_beta/A-B/dlPFC" in W


def test_adding_recordings_does_not_duplicate_known_sessions():
    rng = np.random.default_rng(3)
    hb = _recording("01", "1", np.ones((2, len(LAYOUT))), rng)
    rec = RecordingResult.from_glm(glm(hb, method="ols"), "1", start=pd.Timestamp("2026-02-01 10:00"))
    known = pd.DataFrame({"subject": ["01"], "session": ["1"], "task": ["Task"], "start": ["2026-02-01 09:58"],
                          "phase": ["baseline"]})
    study = add_recordings(Study(sessions=known), [rec])
    assert len(study.sessions) == 1 and study.sessions.phase.iloc[0] == "baseline"
    assert set(rec.contrasts) == {"A", "B"}                          # unfamiliar task: each condition vs zero
