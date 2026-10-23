"""EMA reader, compliance and direction-aware composites on REDCap- and app-shaped exports."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from precisionwear.io import AmbiguousDateWarning, ReaderWarning, parse_timestamps
from precisionwear.io import ema
from precisionwear.io.ema import UnknownDirectionError

HASHED = {"date": "experiment_date_v2_1aed9b", "time": "experiment_time_v2_f9c327",
          "current_mood": "ema_current_mood_v2_8c1d2e", "stress": "ema_stress_v2_a93f01",
          "focus": "ema_focus_v2_35af99", "sleep_hours": "ema_sleep_hours_v2_0d9e1f",
          "activities": "ema_activities_v2_5c2b9a", "energy": "ema_energy_v2_6a7b8c"}
DAYS = pd.date_range("2026-07-09", periods=5, freq="D")       # 9-13 July
CLOCKS = ("09:00", "14:30", "20:15")
#: prompts answered per day, out of three scheduled
ANSWERED = {"90001": [3, 2, 0, 3, 1], "90002": [1, 3, 3, 0, 2]}


def _redcap_rows(subject: str, rng: np.random.Generator, date_format: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A REDCap repeating-instrument export for one subject, and the truth it encodes."""
    rows, truth = [], []
    for day, n in zip(DAYS, ANSWERED[subject]):
        for k, clock in enumerate(CLOCKS):
            answered = k < n
            mood, stress, focus = rng.integers(1, 6, 3)
            date = day.strftime(date_format).lstrip("0").replace("/0", "/") if "/" in date_format else \
                day.strftime(date_format)
            rows.append({"record_id": len(rows) + 1, "redcap_repeat_instrument": "ema",
                         "redcap_repeat_instance": len(rows) + 1, HASHED["date"]: date, HASHED["time"]: clock,
                         HASHED["current_mood"]: mood if answered else "", HASHED["stress"]: stress if answered else "",
                         HASHED["focus"]: focus if answered else "", HASHED["sleep_hours"]: 7 if answered else "",
                         HASHED["activities"]: 3 if answered else "",
                         HASHED["energy"]: rng.integers(90, 101) if answered else "",
                         "ema_notes_v2_3e4f5a": "felt ok" if answered else "", "ema_v2_complete": 2 if answered else 0})
            if answered:
                truth.append({"timestamp": day + pd.Timedelta(clock + ":00"), "current_mood": mood, "stress": stress,
                              "focus": focus})
    return pd.DataFrame(rows), pd.DataFrame(truth)


@pytest.fixture
def redcap(tmp_path):
    rng = np.random.default_rng(11)
    a, truth_a = _redcap_rows("90001", rng, "%m/%d/%y")          # 7/9/26 ... 7/13/26
    b, truth_b = _redcap_rows("90002", rng, "%Y-%m-%d")          # ISO
    a.loc[0, HASHED["stress"]] = 99                              # not-applicable code on a 1-5 item
    truth_a.loc[0, "stress"] = np.nan
    b.loc[3, HASHED["energy"]] = 99                              # a real answer on a 0-100 slider
    a.to_csv(tmp_path / "90001_EMA_raw.csv", index=False)
    b.to_csv(tmp_path / "EMA_90002_export.csv", index=False)
    truth = pd.concat([truth_a.assign(subject="90001"), truth_b.assign(subject="90002")], ignore_index=True)
    return tmp_path, truth, b.loc[3, HASHED["energy"]]


def test_redcap_folder_with_hashed_names_split_datetime_and_mixed_date_formats(redcap):
    folder, truth, _ = redcap
    with pytest.warns(ReaderWarning, match="coded 99 treated as missing"):
        s = ema.read_ema(folder)
    assert set(s.modality) == {"ema"} and sorted(s.subject.unique()) == ["90001", "90002"]
    assert set(s.measure) == {"current_mood", "stress", "focus", "sleep_hours", "activities", "energy"}
    for item in ("current_mood", "stress", "focus"):
        got = s[s.measure == item].set_index(["subject", "timestamp"]).value.sort_index()
        want = truth.dropna(subset=[item]).set_index(["subject", "timestamp"])[item].astype(float).sort_index()
        pd.testing.assert_series_equal(got, want, check_names=False, check_index_type=False)


def test_99_is_kept_where_the_scale_makes_it_an_answer(redcap):
    folder, _, slider = redcap
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ReaderWarning)
        s = ema.read_ema(folder)
    e = s[(s.measure == "energy") & (s.subject == "90002")]
    assert slider == 99 and 99.0 in e.value.to_numpy()
    assert not s[(s.measure == "stress")].value.isin([99]).any()


def test_declared_scale_drops_out_of_range_answers(tmp_path):
    f = tmp_path / "app_90010.csv"
    pd.DataFrame({"completed_at": ["2026-07-09T09:00:00+02:00", "2026-07-09T13:00:00+02:00",
                                   "2026-07-09T18:00:00+02:00"],
                  "stress": [2, 9, 4]}).to_csv(f, index=False)
    cat = ema.item_catalogue({"stress": {"scale": (1, 5)}})
    with pytest.warns(ReaderWarning, match="outside 1-5 dropped"):
        s = ema.read_ema(f, catalogue=cat)
    assert s.value.tolist() == [2.0, 4.0]
    assert s.timestamp.iloc[0] == pd.Timestamp("2026-07-09 09:00")        # local wall clock kept
    assert s.subject.unique().tolist() == ["90010"]


def test_compliance_counts_silent_days(redcap):
    folder, _, _ = redcap
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ReaderWarning)
        s = ema.read_ema(folder)
    starts = {"90001": "2026-07-09", "90002": "2026-07-09"}
    ends = {"90001": "2026-07-13", "90002": "2026-07-13"}
    c = ema.compliance(s, 3, start=starts, end=ends)
    for subj, n in ANSWERED.items():
        d = c.daily[c.daily.subject == subj]
        assert d.answered.tolist() == n and (d.scheduled == 3).all()
        np.testing.assert_allclose(d.rate, np.array(n) / 3)
    summary = c.subjects.set_index("subject")
    assert summary.loc["90001", "answered"] == 9 and summary.loc["90001", "scheduled"] == 15
    assert summary.loc["90002", "days_with_none"] == 1
    assert summary.loc["90001", "rate"] == pytest.approx(9 / 15)
    # without enrolment dates the period ends at the last answer: a final silent day would be invisible
    assert len(ema.compliance(s, 3).daily) == 10


def _prompts(truth: pd.DataFrame) -> pd.DataFrame:
    long = truth.melt(id_vars=["subject", "timestamp"], var_name="measure", value_name="value").dropna()
    return long.assign(modality="ema")


def test_composite_reverse_codes_stress_on_its_scale(redcap):
    _, truth, _ = redcap
    cat = ema.item_catalogue({i: {"scale": (1, 5)} for i in ("current_mood", "stress", "focus")})
    comp = ema.composite(_prompts(truth), ["current_mood", "stress", "focus"], "wellbeing", catalogue=cat)
    full = truth.dropna()
    want = (full.current_mood + (6 - full.stress) + full.focus) / 3
    got = comp.set_index(["subject", "timestamp"]).value
    np.testing.assert_allclose(got.loc[list(zip(full.subject, full.timestamp))].to_numpy(), want.to_numpy())
    assert len(comp) == len(full)                         # the prompt with stress missing is not a different mix

    oriented = ema.orient(_prompts(truth), cat)
    assert "stress_r" in set(oriented.measure) and "stress" not in set(oriented.measure)
    r = oriented[oriented.measure == "stress_r"].value.to_numpy()
    np.testing.assert_allclose(r, 6 - truth.stress.dropna().to_numpy())


def test_composite_refuses_what_cannot_be_combined(redcap):
    _, truth, _ = redcap
    data = _prompts(truth.assign(craving=2.0, sleep_hours=7.0))
    cat = ema.item_catalogue({i: {"scale": (1, 5)} for i in ("current_mood", "stress", "focus")})
    with pytest.raises(UnknownDirectionError, match="craving"):
        ema.composite(data, ["current_mood", "craving"], "x", catalogue=cat)
    with pytest.raises(UnknownDirectionError, match="not ratings"):
        ema.composite(data, ["current_mood", "sleep_hours"], "x", catalogue=cat)
    with pytest.raises(UnknownDirectionError, match="scales"):
        ema.composite(data, ["current_mood", "stress"], "x")             # no scale declared
    cat2 = ema.item_catalogue({"craving": {"direction": "higher_worse", "scale": (0, 10)}}, base=cat)
    with pytest.raises(UnknownDirectionError, match="different"):
        ema.composite(data, ["current_mood", "craving"], "x", catalogue=cat2)
    z = ema.composite(data, ["current_mood", "stress"], "x", catalogue=cat, standardise=True)
    assert np.isfinite(z.value).all()


def test_standardised_composite_points_the_declared_way():
    rng = np.random.default_rng(5)
    n = 400
    latent = rng.standard_normal(n)
    t = pd.date_range("2026-01-01", periods=n, freq="5h")
    mood = np.clip(np.round(3 + latent + 0.5 * rng.standard_normal(n)), 1, 5)
    stress = np.clip(np.round(50 - 15 * latent + 8 * rng.standard_normal(n)), 0, 100)   # higher = worse
    data = pd.concat([pd.DataFrame({"subject": "1", "timestamp": t, "modality": "ema", "measure": m, "value": v})
                      for m, v in (("mood", mood), ("stress", stress))])
    cat = ema.item_catalogue({"mood": {"scale": (1, 5)}, "stress": {"scale": (0, 100)}})
    comp = ema.composite(data, ["mood", "stress"], "affect", catalogue=cat, standardise=True)
    assert np.corrcoef(comp.value, latent)[0, 1] > 0.9           # oriented items reinforce, not cancel
    worse = ema.composite(data, ["mood", "stress"], "distress", catalogue=cat, standardise=True,
                          toward="higher_worse")
    np.testing.assert_allclose(worse.value, -comp.value)


def test_clean_item_names():
    assert ema.clean_item_name("ema_focus_v2_35af99") == "focus"
    assert ema.clean_item_name("ema_study_meds_yes_no_v3_0a1b2c") == "study_meds_yes_no"
    assert ema.clean_item_name("Mood (1-5)") == "mood_1_5"


def test_date_format_is_decided_per_column():
    got = parse_timestamps(["7/13/26 9:00", "7/5/26 9:00", "2026-07-12 10:00"])
    assert got.tolist() == [pd.Timestamp("2026-07-13 09:00"), pd.Timestamp("2026-07-05 09:00"),
                            pd.Timestamp("2026-07-12 10:00")]
    assert parse_timestamps(["13/7/26", "5/7/26"]).tolist() == [pd.Timestamp("2026-07-13"),
                                                                pd.Timestamp("2026-07-05")]
    with pytest.warns(AmbiguousDateWarning):
        parse_timestamps(["7/5/26", "7/6/26"])
    with pytest.raises(ValueError, match="day-first"):
        parse_timestamps(["13/7/26", "7/13/26"])


def test_date_only_export_warns_that_only_day_rules_fit(tmp_path):
    f = tmp_path / "90020_daily.csv"
    pd.DataFrame({"survey_date": ["2026-07-09", "2026-07-10"], "mood": [3, 4]}).to_csv(f, index=False)
    with pytest.warns(ReaderWarning, match="day-scale"):
        s = ema.read_ema(f)
    assert s.timestamp.tolist() == [pd.Timestamp("2026-07-09"), pd.Timestamp("2026-07-10")]
