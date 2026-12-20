"""Wristband reader: vendor-shaped files in, planted values out."""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import karun
from karun.core import STREAM_COLUMNS
from karun.io import ReaderWarning, TimeZoneWarning
from karun.io import wristband as wb

T0 = pd.Timestamp("2026-01-05 08:00:00")


def _minutes(n: int, start: pd.Timestamp = T0) -> pd.DatetimeIndex:
    return pd.date_range(start, periods=n, freq="min")


def test_catalogue_kinds_fix_the_aggregation():
    t = wb.measure_table()
    assert set(t.loc[t.kind == "count", "aggregation"]) == {"sum"}
    assert wb.get_measure("Steps").default_rule == "daily_sum"
    assert wb.get_measure("SleepMinutes").default_rule == "previous_night"
    assert wb.get_measure("HRV_RMSSD").default_rule == "presession"
    assert wb.get_measure("NotAMeasure") is None


def test_only_the_webe_preset_claims_to_be_verified():
    table = wb.preset_table(directory=Path("/nonexistent"))
    assert {"generic_long", "generic_wide", "fitbit", "empatica_e4", "garmin", "oura", "whoop", "webe"} <= set(table.id)
    assert set(table.id[table.verified]) == {"webe"}


def _write_webe(path: Path, start_epoch: int, n: int, *, eda_mS: float = 0.01) -> None:
    """A WeBe-shaped report: banner line, header, timed vitals rows with untimed optical rows between."""
    cols = ["timestamp", "temperature", "grn_count", "grn2Cnt", "irCnt", "redCnt", "accelx", "accely", "accelz",
            "heart_rate_estim", "hr_confidence", "rr_interbeat_interval", "rr_confidence", "activity_class",
            "skin_contact_state", "walk_steps", "run_steps", "kcal", "cadence", "event", "eda"]
    lines = ["Vital Values Report, Patient Name : TEST , Device ID : We-Be 0000", ",".join(cols)]
    for i in range(n):
        hr = 0 if i == 1 else 70 + i               # one dropped heart-rate reading
        lines.append(",".join(f'"{v}"' for v in [start_epoch + i, 33.0, 1, 1, 1, 1, 0, 0, 1, hr, 0, 0, 0, 0, 2,
                                                  i, 0, 100 + i, 0, 0, eda_mS if i % 2 else 0.0]))
        for _ in range(3):
            lines.append(",".join(['""'] + ['"1"'] * 8 + ['"60"'] + ['""'] * 3 + ['"2"', '"0"', '"0"', '"0"',
                                                                                   '"0"', '"0"', '"0"']))
    path.write_text("\n".join(lines) + "\n")


def test_webe_report_keeps_timed_vitals_and_converts_units(tmp_path):
    f = tmp_path / "Session1.csv"
    _write_webe(f, int(pd.Timestamp("2026-01-05 15:00:00", tz="UTC").timestamp()), 6)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ReaderWarning)
        s = wb.read_wristband(f, "webe", subject="s1", tz="UTC")
    by = s.groupby("measure").value
    assert set(s.measure) == {"HeartRate", "SkinTemp", "EDA"}          # no kcal, steps or zero-only IBI
    assert by.size()["HeartRate"] == 5 and by.size()["SkinTemp"] == 6   # untimed rows gone, zero HR dropped
    assert sorted(s[s.measure == "EDA"].value.unique()) == [0.0, 10.0]  # mS -> uS; zero EDA is a reading
    assert s.timestamp.min() == pd.Timestamp("2026-01-05 15:00:00")


@pytest.mark.parametrize("header, expected, how", [
    ("HeartRate", "HeartRate", "exact"), ("bpm", "HeartRate", "alias"), ("HR (bpm)", "HeartRate", "loose"),
    ("hrv_ms", "HRV_RMSSD", "loose"), ("EDA [uS]", "EDA", "loose"), ("favourite_colour", None, "none")])
def test_header_matching(header, expected, how):
    assert wb.match_measure(header) == (expected, how)


def test_generic_wide_file_recovers_planted_values(tmp_path):
    n = 120
    hr = 60 + 0.1 * np.arange(n)
    df = pd.DataFrame({"timestamp": _minutes(n).strftime("%Y-%m-%d %H:%M:%S"), "subject": "90001",
                       "HR (bpm)": hr, "steps": np.arange(n) % 7, "skin_temp": 33.5, "notes": "ok"})
    f = tmp_path / "export.csv"
    df.to_csv(f, index=False)

    m = wb.propose_mapping(f)
    frame = m.to_frame().set_index("source")
    assert frame.loc["timestamp", "role"] == "time" and frame.loc["subject", "role"] == "subject"
    assert frame.loc["HR (bpm)", ["measure", "confidence"]].tolist() == ["HeartRate", "loose"]
    assert frame.loc["notes", "role"] == "ignore"

    s = wb.read_wristband(f)
    assert list(s.columns) == STREAM_COLUMNS and set(s.modality) == {"wristband"}
    got = s[s.measure == "HeartRate"].sort_values("timestamp")
    np.testing.assert_allclose(got.value, hr)
    assert got.timestamp.iloc[0] == T0 and got.timestamp.iloc[-1] == T0 + pd.Timedelta(minutes=n - 1)
    assert s[s.measure == "Steps"].value.sum() == (np.arange(n) % 7).sum()


def test_edited_mapping_is_used_and_round_trips_as_a_preset(tmp_path, monkeypatch):
    monkeypatch.setenv("KARUN_PRESET_DIR", str(tmp_path / "presets"))
    df = pd.DataFrame({"recorded": _minutes(30).astype(str), "pid": "90007", "pulse_ox": 97.0, "xyz": 0.4})
    f = tmp_path / "vendor.csv"
    df.to_csv(f, index=False)
    m = wb.propose_mapping(f)
    assert m.column("time") is None                        # nothing it could recognise
    with pytest.raises(ValueError, match="no timestamp column"):
        wb.read_wristband(f, mapping=m)

    m.set("recorded", role="time").set("pid", role="subject").set("pulse_ox", measure="SpO2")
    m.set("xyz", measure="ActivityLevel", scale=2.0)
    s = wb.read_wristband(f, mapping=m)
    assert set(s.subject) == {"90007"}
    assert s.groupby("measure").value.first().to_dict() == {"ActivityLevel": 0.8, "SpO2": 97.0}

    path = wb.save_preset(m.to_preset("lab_band", "Lab band", verified=True))
    assert path.parent == tmp_path / "presets"
    assert Path(karun.__file__).parent not in path.parents
    p = wb.get_preset("lab_band")
    assert p.verified and p.layout == "wide" and p.target("pulse_ox").measure == "SpO2"
    again = wb.read_wristband(f, "lab_band")              # the preset alone now reads the file
    pd.testing.assert_frame_equal(again, s)


def test_saved_preset_overrides_builtin_and_bad_files_are_skipped(tmp_path):
    d = tmp_path / "p"
    mine = wb.BrandPreset("fitbit", "My Fitbit", "wide", True, {"pulse": wb.Target("HeartRate")})
    wb.save_preset(mine, d)
    (d / "broken.json").write_text("{not json")
    with pytest.warns(ReaderWarning, match="unreadable preset broken.json"):
        presets = wb.available_presets(d)
    assert presets["fitbit"].name == "My Fitbit" and presets["oura"] == wb.BUILTIN_PRESETS["oura"]
    assert json.loads((d / "fitbit.json").read_text())["verified"] is True


def test_fitbit_style_folder_with_sleep_summaries(tmp_path):
    root = tmp_path / "wearables"
    for subj, offset in (("90001", 0), ("90002", 5)):
        folder = root / subj / "fitbit"
        folder.mkdir(parents=True)
        hr = pd.DataFrame({"dateTime": _minutes(60).strftime("%m/%d/%y %H:%M:%S"), "bpm": 70 + offset,
                           "confidence": 3})
        hr.to_csv(folder / "heart_rate_2026-01-05.csv", index=False)
        sleep = pd.DataFrame({"dateOfSleep": ["2026-01-05", "2026-01-06"],
                              "startTime": ["2026-01-04T23:10:00.000", "2026-01-05T23:40:00.000"],
                              "endTime": ["2026-01-05T07:02:00.000", "2026-01-06T06:30:00.000"],
                              "minutesAsleep": [400 + offset, 350], "efficiency": [91, 88], "logType": "auto_detected"})
        sleep.to_csv(folder / "sleep_2026-01.csv", index=False)
    s = wb.read_wristband(root, "fitbit", dayfirst=False)
    assert sorted(s.subject.unique()) == ["90001", "90002"]    # from the folder, not the dated file name
    hr = s[s.measure == "HeartRate"].groupby("subject").value.mean()
    assert hr.to_dict() == {"90001": 70.0, "90002": 75.0}
    sl = s[(s.measure == "SleepMinutes") & (s.subject == "90002")].sort_values("timestamp")
    assert sl.value.tolist() == [405.0, 350.0]
    assert sl.timestamp.iloc[0] == pd.Timestamp("2026-01-05 07:02")      # stamped at waking


def test_oura_durations_are_converted_from_seconds(tmp_path):
    df = pd.DataFrame({"day": ["2026-01-05", "2026-01-06"], "bedtime_end": ["2026-01-05T07:00:00+01:00"] * 2,
                       "total_sleep_duration": [27000, 25200], "average_hrv": [45, 52]})
    f = tmp_path / "oura_90003.csv"
    df.to_csv(f, index=False)
    s = wb.read_wristband(f, "oura")
    assert s[s.measure == "SleepMinutes"].value.tolist() == [450.0, 420.0]
    assert s.subject.unique().tolist() == ["90003"]
    assert s.timestamp.iloc[0] == pd.Timestamp("2026-01-05 07:00")    # wall clock as written


def test_generic_long_layout_maps_labels_and_reports_the_rest(tmp_path):
    rows = [(t, "90004", lab, v) for t in _minutes(10).astype(str)
            for lab, v in (("hr", 64.0), ("eda", 0.5), ("mystery", 1.0))]
    f = tmp_path / "long.csv"
    pd.DataFrame(rows, columns=["timestamp", "participant", "metric", "value"]).to_csv(f, index=False)
    m = wb.propose_mapping(f, "generic_long")
    assert {e.source: e.measure for e in m.measures()} == {"hr": "HeartRate", "eda": "EDA"}
    with pytest.warns(ReaderWarning, match=r"\['mystery'\]"):
        s = wb.read_wristband(f, "generic_long")
    assert s.groupby("measure").size().to_dict() == {"EDA": 10, "HeartRate": 10}


def _write_e4(folder: Path, t0: float) -> None:
    folder.mkdir(parents=True)
    (folder / "HR.csv").write_text(f"{t0:.6f}\n1.000000\n" + "".join(f"{70 + k % 3:.2f}\n" for k in range(600)))
    (folder / "EDA.csv").write_text(f"{t0:.6f}\n4.000000\n" + "".join("0.250000\n" for _ in range(2400)))
    acc = "".join("32,32,-32\n" for _ in range(320))
    (folder / "ACC.csv").write_text(f"{t0:.6f}, {t0:.6f}, {t0:.6f}\n32.000000, 32.000000, 32.000000\n" + acc)
    (folder / "IBI.csv").write_text(f"{t0:.6f}, IBI\n" + "".join(f"{0.8 * (k + 1):.6f},0.800000\n" for k in range(50)))
    (folder / "tags.csv").write_text(f"{t0 + 30:.2f}\n")


def test_e4_folder_reconstructs_time_from_start_and_rate(tmp_path):
    utc_start = pd.Timestamp("2026-01-05 15:00:00", tz="UTC")
    _write_e4(tmp_path / "90005" / "1767625200_A01234", utc_start.timestamp())
    s = wb.read_wristband(tmp_path / "90005", "empatica_e4", tz="America/New_York")
    assert set(s.subject) == {"90005"}
    hr = s[s.measure == "HeartRate"]
    assert len(hr) == 600 and hr.timestamp.min() == pd.Timestamp("2026-01-05 10:00:00")
    eda = s[s.measure == "EDA"]
    assert eda.timestamp.diff().dropna().eq(pd.Timedelta(milliseconds=250)).all()
    acc = s[s.measure == "ActivityLevel"]
    np.testing.assert_allclose(acc.value, np.sqrt(3) * 32 / 64)        # vector magnitude in g
    assert len(acc) == 320
    np.testing.assert_allclose(s[s.measure == "IBI"].value, 800.0)


def test_epoch_times_without_a_zone_warn_and_stay_utc(tmp_path):
    _write_e4(tmp_path / "90006" / "rec", pd.Timestamp("2026-01-05 15:00:00", tz="UTC").timestamp())
    with pytest.warns(TimeZoneWarning, match="UTC"):
        s = wb.read_wristband(tmp_path / "90006", "empatica_e4")
    assert s[s.measure == "HeartRate"].timestamp.min() == pd.Timestamp("2026-01-05 15:00:00")


def test_rmssd_from_ibi_recovers_planted_value_and_skips_dropped_beats():
    rng = np.random.default_rng(3)
    ibi = 800 + 25 * np.where(np.arange(400) % 2, 1, -1)              # successive differences of 50 ms
    t = T0 + pd.to_timedelta(np.cumsum(ibi), unit="ms")
    keep = np.ones(ibi.size, bool)
    keep[rng.choice(np.arange(5, 395), 20, replace=False)] = False     # beats the wrist could not resolve
    streams = pd.DataFrame({"subject": "1", "timestamp": t[keep], "modality": "wristband", "measure": "IBI",
                            "value": ibi[keep].astype(float)})
    hrv = wb.rmssd_from_ibi(streams, "1min")
    assert len(hrv) >= 4 and set(hrv.measure) == {"HRV_RMSSD"}
    np.testing.assert_allclose(hrv.value, 50.0)


def test_folder_reader_skips_unreadable_files_with_a_warning(tmp_path):
    (tmp_path / "90008").mkdir()
    pd.DataFrame({"timestamp": _minutes(5).astype(str), "hr": 60}).to_csv(tmp_path / "90008" / "a.csv", index=False)
    pd.DataFrame({"foo": [1, 2]}).to_csv(tmp_path / "90008" / "b.csv", index=False)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        s = wb.read_wristband(tmp_path)
    assert any("skipped b.csv" in str(x.message) for x in w)
    assert len(s) == 5 and set(s.subject) == {"90008"}


def test_subject_id_needs_a_whole_folder_name():
    """A number inside a longer folder name (a temp dir, a year, an E4 epoch folder) is not a subject."""
    from pathlib import Path
    from karun.io._common import subject_from_path
    assert subject_from_path(Path("/x/pytest-102/test_a0/hr.csv")) is None
    assert subject_from_path(Path("/x/study_2026/run/hr.csv")) is None
    assert subject_from_path(Path("/d/1001/wristband/hr.csv")) == "1001"
    assert subject_from_path(Path("/d/sub-1002/ema/x.csv")) == "1002"
    assert subject_from_path(Path("/d/1004/1767625200_A01234/EDA.csv")) == "1004"
    assert subject_from_path(Path("/t/pytest-102/x/90051_EMA_raw.csv")) == "90051"
