"""Alignment rules recover values planted in exactly the windows they claim."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from karun import Study
from karun.align import AlignmentWarning, align, default_rule, rule, rule_table

N_SES = 6
DAY0 = pd.Timestamp("2026-03-02")
START_HOUR = {"A": 10, "B": 15}


def _sessions() -> pd.DataFrame:
    rows = [{"subject": s, "session": str(k + 1), "start": DAY0 + pd.Timedelta(days=k, hours=h),
             "end": DAY0 + pd.Timedelta(days=k, hours=h + 1), "task": task}
            for s, h in START_HOUR.items() for k in range(N_SES) for task in ("NBack", "Flanker")]
    rows.append({"subject": "C", "session": "1", "start": DAY0 + pd.Timedelta(hours=9),
                 "end": DAY0 + pd.Timedelta(hours=10), "task": "NBack"})            # nothing recorded
    rows.append({"subject": "A", "session": "7", "start": pd.NaT, "end": pd.NaT, "task": "NBack"})
    return pd.DataFrame(rows)


def _streams() -> pd.DataFrame:
    """Minute heart rate and steps, nightly sleep, daily resting HR and EMA prompts, with planted truth."""
    out = []
    for s, h in START_HOUR.items():
        t = pd.date_range(DAY0 - pd.Timedelta(days=4), DAY0 + pd.Timedelta(days=N_SES + 1), freq="min",
                          inclusive="left")
        hr = np.full(t.size, 60.0)
        for k in range(N_SES):
            start = DAY0 + pd.Timedelta(days=k, hours=h)
            hr[(t >= start - pd.Timedelta(hours=2)) & (t < start)] = 70 + k
            hr[(t >= start) & (t < start + pd.Timedelta(hours=1))] = 90
            hr[(t >= start + pd.Timedelta(hours=1)) & (t < start + pd.Timedelta(hours=3))] = 80
        day_index = ((t - DAY0) // pd.Timedelta(days=1)).to_numpy()
        steps = (day_index + 10).astype(float)                       # per minute; day total 1440 * (d + 10)
        out += [pd.DataFrame({"subject": s, "timestamp": t, "modality": "wristband", "measure": m, "value": v})
                for m, v in (("HeartRate", hr), ("Steps", steps))]
        days = pd.date_range(DAY0 - pd.Timedelta(days=4), periods=N_SES + 5, freq="D")
        out.append(pd.DataFrame({"subject": s, "timestamp": days + pd.Timedelta(minutes=5), "modality": "wristband",
                                 "measure": "RestingHR", "value": 50.0 + np.arange(days.size)}))
        sleep = [(DAY0 + pd.Timedelta(days=k, hours=7), 400.0 + 10 * k) for k in range(N_SES)]
        sleep += [(DAY0 + pd.Timedelta(days=1, hours=3), 30.0),               # second bout of night 2
                  (DAY0 + pd.Timedelta(days=1, hours=-12), 45.0)]             # midday nap the day before
        out.append(pd.DataFrame({"subject": s, "timestamp": [x[0] for x in sleep], "modality": "wristband",
                                 "measure": "SleepMinutes", "value": [x[1] for x in sleep]}))
        ema = []
        for k in range(N_SES):
            start = DAY0 + pd.Timedelta(days=k, hours=h)
            near = start - pd.Timedelta(hours=4 if k == 4 else 1)              # session 5: too far to count
            ema += [(near, "stress", float(k + 1)), (start + pd.Timedelta(hours=3.5), "stress", 9.0)]
            day = start.normalize()
            ema += [(day + pd.Timedelta(hours=x), "mood", float(v)) for x, v in ((8, 2), (12, 3), (19, 7))]
        out.append(pd.DataFrame(ema, columns=["timestamp", "measure", "value"]).assign(subject=s, modality="ema"))
    return pd.concat(out, ignore_index=True)


@pytest.fixture(scope="module")
def result():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", AlignmentWarning)
        return align(_streams(), _sessions(), {"HeartRate": ["presession", "during", "postsession"],
                                               "Steps": ["daily_sum", rule("rolling_mean", days=3)]})


def _values(res, feature: str, subject: str = "A") -> pd.Series:
    f = res.features
    return f[(f.measure == feature) & (f.subject == subject)].set_index("session").value.sort_index()


def test_defaults_follow_the_measure():
    assert default_rule("wristband", "SleepMinutes") == "previous_night"
    assert default_rule("wristband", "Steps") == "daily_sum"
    assert default_rule("ema", "mood") == "same_day_mean"
    assert default_rule("ema", "stress") == "nearest"
    assert default_rule("ema", "never_declared") == "nearest"
    assert default_rule("wristband", "SomeChannel") == "during"
    assert default_rule("wristband", "HeartRate") == "during"
    assert set(rule_table().rule) >= {"presession", "during", "postsession", "same_day_mean", "daily_sum",
                                      "previous_day", "previous_night", "nearest", "last", "rolling_mean"}


@pytest.mark.parametrize("subject", ["A", "B"])
def test_heart_rate_windows_recover_planted_levels(result, subject):
    sessions = [str(k + 1) for k in range(N_SES)]
    assert _values(result, "HeartRate_presession", subject)[sessions].tolist() == [70.0 + k for k in range(N_SES)]
    assert (_values(result, "HeartRate_during", subject)[sessions] == 90).all()
    assert (_values(result, "HeartRate_postsession", subject)[sessions] == 80).all()


def test_one_row_per_session_whatever_the_number_of_tasks(result):
    f = result.features
    assert not f.duplicated(["subject", "session", "measure"]).any()
    assert set(f.task) == {"all"}


def test_counts_are_summed_over_the_day_and_rolled(result):
    daily = _values(result, "Steps_daily_sum")
    assert daily.tolist() == [1440.0 * (k + 10) for k in range(N_SES)]
    rolled = _values(result, "Steps_rolling_mean")
    assert rolled["1"] == pytest.approx(1440 * np.mean([7, 8, 9]))     # the three days before day 0
    assert rolled["4"] == pytest.approx(1440 * np.mean([10, 11, 12]))


def test_an_averaging_rule_on_a_count_is_corrected_with_a_warning():
    with pytest.warns(AlignmentWarning, match="Steps is a count"):
        res = align(_streams(), _sessions(), {"Steps": "same_day_mean"}, measures=["Steps"])
    assert _values(res, "Steps")["2"] == 1440.0 * 11


def test_summing_a_rate_is_refused():
    with pytest.raises(ValueError, match="must be averaged"):
        align(_streams(), _sessions(), {"HeartRate": "daily_sum"}, measures=["HeartRate"])


def test_sleep_belongs_to_the_previous_night(result):
    sleep = _values(result, "SleepMinutes")
    want = [400.0 + 10 * k for k in range(N_SES)]
    want[1] += 30.0                                   # the split night is summed; the nap is not in it
    assert sleep.loc[[str(k + 1) for k in range(N_SES)]].tolist() == want
    # the same measure on a forward-looking window would be empty: the mistake the rule exists for
    with pytest.warns(AlignmentWarning) as caught:
        res = align(_streams(), _sessions(), {"SleepMinutes": "presession"}, measures=["SleepMinutes"])
    assert res.features.empty
    messages = " ".join(str(w.message) for w in caught)
    assert "no value in any session" in messages and "about one reading per day" in messages


def test_resting_hr_comes_from_the_previous_day(result):
    rhr = _values(result, "RestingHR")
    assert rhr["1"] == 53.0 and rhr["6"] == 58.0      # day index of DAY0 is 4 in the planted series


def test_ema_nearest_prompt_within_tolerance_and_same_day_mean(result):
    stress = _values(result, "stress")
    assert stress.to_dict() == {"1": 1.0, "2": 2.0, "3": 3.0, "4": 4.0, "6": 6.0}
    cov = result.coverage.set_index(["subject", "session", "feature"])
    assert cov.loc[("A", "5", "stress"), "reason"] == "no readings in window"
    mood = _values(result, "mood")
    assert np.allclose(mood.loc[[str(k + 1) for k in range(N_SES)]], 4.0)
    with pytest.warns(AlignmentWarning, match="no value in any session"):
        tight = align(_streams(), _sessions(), {"stress": rule("nearest", window=(-0.5, 0.5))}, measures=["stress"])
    assert tight.features.empty


def test_coverage_explains_every_missing_value(result):
    cov = result.coverage.set_index(["subject", "session", "feature"])
    assert cov.loc[("C", "1", "HeartRate_presession"), "reason"] == "no readings for subject"
    assert cov.loc[("A", "7", "HeartRate_presession"), "reason"] == "no start time"
    assert set(result.coverage.reason) <= {"ok", "no readings for subject", "no start time", "no readings in window"}
    summ = result.summary().set_index("feature")
    n_total = 2 * N_SES + 2
    assert summ.loc["HeartRate_presession", "sessions_total"] == n_total
    assert summ.loc["HeartRate_presession", "sessions_with_value"] == 2 * N_SES
    assert summ.loc["HeartRate_presession", "readings_used"] == 2 * N_SES * 120
    assert summ.loc["stress", "sessions_with_value"] == 2 * (N_SES - 1)


def test_all_missing_values_in_window_are_reported_as_such():
    s = _streams()
    s.loc[s.measure == "HeartRate", "value"] = np.nan
    with pytest.warns(AlignmentWarning):
        res = align(s, _sessions(), measures=["HeartRate"])
    reasons = res.coverage.set_index(["subject", "session"]).reason
    assert reasons[("A", "1")] == "all readings in window missing"


def test_zoned_session_times_keep_their_wall_clock():
    zoned = _sessions().assign(start=lambda d: d.start.dt.tz_localize("Europe/Berlin"),
                               end=lambda d: d.end.dt.tz_localize("Europe/Berlin"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", AlignmentWarning)
        a = align(_streams(), zoned, measures=["HeartRate"]).features
        b = align(_streams(), _sessions(), measures=["HeartRate"]).features
    pd.testing.assert_frame_equal(a, b)


def test_a_nightly_summary_under_a_window_rule_warns():
    nightly = _streams().query("measure == 'SleepMinutes'").assign(measure="HRV_RMSSD")
    with pytest.warns(AlignmentWarning, match="using 'previous_night' instead"):
        default = align(nightly, _sessions())
    assert set(default.coverage.rule) == {"previous_night"}
    assert len(default.features) == 2 * N_SES                  # every session has the night before it
    with pytest.warns(AlignmentWarning) as caught:
        align(nightly, _sessions(), {"HRV_RMSSD": "during"})  # an explicit window rule still warns
    assert any("about one reading per day" in str(w.message) for w in caught)
    with warnings.catch_warnings():
        warnings.simplefilter("error", AlignmentWarning)
        res = align(nightly, _sessions(), {"HRV_RMSSD": "last"})
    assert len(res.features) == 2 * N_SES


def test_day_resolution_session_times_warn_for_hour_scale_rules():
    coarse = _sessions().assign(start=lambda d: d.start.dt.normalize(), end=lambda d: d.end.dt.normalize())
    with pytest.warns(AlignmentWarning, match="only known to the day"):
        align(_streams(), coarse, measures=["HeartRate"])


def test_study_input_adds_features():
    study = Study(sessions=_sessions(), streams=_streams())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", AlignmentWarning)
        res = align(study, add=True)
    assert len(study.features) == len(res.features)
    W = study.wide()
    assert {"wristband:HeartRate", "wristband:SleepMinutes", "ema:mood"} <= set(W.columns)
    row = W[(W.subject == "B") & (W.session == "3")].iloc[0]
    assert row["wristband:HeartRate"] == 90.0          # default: the session window


def test_sensor_default_falls_back_to_presession_without_session_ends():
    no_end = _sessions().drop(columns="end")
    with pytest.warns(AlignmentWarning, match="falling back to 'presession'"):
        res = align(_streams(), no_end, measures=["HeartRate"])
    assert res.coverage.rule.unique().tolist() == ["presession"]
    assert _values(res, "HeartRate")["3"] == 72.0
    with warnings.catch_warnings():
        warnings.simplefilter("error", AlignmentWarning)
        explicit = align(_streams(), _sessions(), {"HeartRate": "during"}, measures=["HeartRate"])
    assert (explicit.coverage.dropna(subset=["value"]).rule == "during").all()


def test_effective_default_matches_what_align_uses():
    from karun.align import effective_default
    nightly = _streams().query("measure == 'SleepMinutes'").assign(measure="HRV_RMSSD")
    assert effective_default("wristband", "HRV_RMSSD", nightly, _sessions()) == "previous_night"
    hr = _streams().query("measure == 'HeartRate'")
    assert effective_default("wristband", "HeartRate", hr, _sessions()) == "during"
    assert effective_default("wristband", "HeartRate", hr, _sessions().drop(columns="end")) == "presession"
    assert effective_default("ema", "stress") == "nearest"
