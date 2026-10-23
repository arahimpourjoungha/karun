"""Raw files written by the simulator round-trip through pandas and through the package's readers."""
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.signal import welch

from precisionwear.simulate import DesignConfig, StudyConfig, simulate_study
from precisionwear.simulate.fnirs_raw import DARK, task_regressor
from precisionwear.simulate.raw import BAND_EDGES


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    cfg = StudyConfig(design=DesignConfig(n_subjects=3, n_sessions=3, n_baseline=1))
    sim = simulate_study(cfg)
    root = tmp_path_factory.mktemp("raw")
    manifest = sim.write_raw(root, sessions=[1], subjects=["1001", "1002", "1003"], eeg_seconds=20)
    return sim, root, manifest


def _streams(sim, subject, modality):
    s = sim.study.streams
    return s[(s["subject"] == subject) & (s["modality"] == modality)]


def _same(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    keys = ["subject", "timestamp", "measure"]
    return a[keys + ["value"]].merge(b[keys + ["value"]], on=keys, how="outer", suffixes=("_sim", "_read"),
                                     indicator=True)


def test_manifest_lists_every_file(written):
    sim, root, man = written
    assert all(pd.io.common.file_exists(p) for p in man["path"])
    assert (root / "simulation_manifest.csv").is_file()
    fn = man[man["modality"] == "fnirs"]
    assert set(fn["task"]) == {"NBack", "Flanker", "Rest"}
    assert (fn["kind"] == "behaviour").sum() == 3 * 2             # rest has no behavioural file
    assert (man["modality"] == "eeg").sum() == 3 * 3
    assert set(man.loc[man["modality"] == "ema", "subject"]) == {"1001", "1002", "1003"}


def test_wristband_csvs_parse_back_with_pandas(written):
    sim, root, _ = written
    folder = root / "1001" / "wristband"
    hr = pd.read_csv(folder / "heart_rate.csv")
    hr["timestamp"] = pd.to_datetime(hr["dateTime"], format="%m/%d/%Y %I:%M:%S %p")
    sim_hr = _streams(sim, "1001", "wristband").query("measure == 'HeartRate'")
    assert np.array_equal(hr["timestamp"].to_numpy(), sim_hr["timestamp"].to_numpy())
    assert np.array_equal(hr["bpm"].to_numpy(), sim_hr["value"].to_numpy())
    assert not hr["dateTime"].str.match(r"0\d/").any()            # no zero padding, as exported
    sleep = pd.read_csv(folder / "sleep.csv", parse_dates=["endTime"])
    sim_sleep = _streams(sim, "1001", "wristband").query("measure == 'SleepMinutes'")
    assert np.array_equal(sleep["endTime"].to_numpy(), sim_sleep["timestamp"].to_numpy())
    assert np.array_equal(sleep["minutesAsleep"].to_numpy(), sim_sleep["value"].to_numpy())
    steps = pd.read_csv(folder / "steps.csv")
    assert len(steps) == len(sim.wristband["1001"].minutes) and len(hr) < len(steps)   # non-wear has no HR


def test_ema_export_codes_and_formats(written):
    sim, root, _ = written
    truth = sim.truth
    items = list(truth.ema_items["item"])
    fmt = truth.subjects.set_index("subject")["ema_date_format"]
    assert fmt.nunique() == 3                                      # three subjects, three date formats
    for sid in ("1001", "1002", "1003"):
        df = pd.read_csv(root / sid / "ema" / f"{sid}_ema_export.csv", dtype=str, keep_default_na=False)
        prompts = truth.ema_prompts[truth.ema_prompts["subject"] == sid]
        assert len(df) == len(prompts)
        unanswered = df[df["ema_complete"] == "0"]
        assert (unanswered[items] == "99").all().all() and (unanswered["ema_date"] == "").all()
        answered = df[df["ema_complete"] == "2"]
        when = pd.to_datetime(answered["ema_date"] + " " + answered["ema_time"], format=fmt[sid] + " %H:%M")
        long = pd.DataFrame({"subject": sid, "timestamp": np.repeat(when.to_numpy(), len(items)),
                             "measure": np.tile(items, len(answered)),
                             "value": answered[items].astype(int).to_numpy().ravel()})
        long = long[long["value"] != 99]
        m = _same(_streams(sim, sid, "ema"), long)
        assert (m["_merge"] == "both").all()


def test_study_wide_ema_export(written, tmp_path):
    sim, _, _ = written
    man = sim.write_raw(tmp_path, modalities=("ema",), ema_per_subject=False)
    df = pd.read_csv(man.loc[man["modality"] == "ema", "path"].iloc[0], dtype=str)
    assert set(df["record_id"]) == {"1001", "1002", "1003"} and len(df) == len(sim.truth.ema_prompts)


def test_fnirs_recordings_read_by_wnirs_and_encode_the_map(written):
    wio = pytest.importorskip("wnirs.io")
    from wnirs.preproc import mbll, optical_density
    sim, _, man = written
    for r in man[(man["modality"] == "fnirs") & (man["kind"] == "sensor")].itertuples():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            raw = wio.read_brain_games(r.path)
        assert (raw.subject, raw.session, raw.task) == (r.subject, r.session, r.task)
        assert raw.intensity.shape[1:] == (37, 2) and abs(raw.fs - 7.05) < 0.05
        if r.task == "Rest":
            assert len(raw.conditions) == 0
            continue
        trials = sim.trials.query("subject == @r.subject and session == @r.session and task == @r.task")
        assert sorted(raw.conditions.name) == sorted(trials["condition"].unique())
        assert len(raw.trials) == len(trials)
        assert np.allclose(raw.trials["ResponseTime"], np.where(trials["rt"] > 0, trials["rt"], 0), atol=1e-6)
        # a GLM with a short-channel regressor gets the planted map back
        hbo, _ = mbll(optical_density(raw.intensity - DARK), wavelengths=(750.0, 860.0))
        long = raw.layout["Type"].to_numpy() == 1
        reg = task_regressor(raw.time, raw.trials.rename(columns={"Onset": "onset", "Duration": "duration"}))
        X = np.column_stack([np.ones_like(reg), reg, np.nanmean(hbo[:, ~long], axis=1)])
        beta_hat = np.linalg.lstsq(X, hbo[:, long], rcond=None)[0][1]
        planted = next(m.measure for m in sim.study.maps[("fnirs", r.task, "hbo_beta/task")]
                       if m.subject == r.subject and m.session == r.session)
        assert np.corrcoef(beta_hat, planted)[0, 1] > 0.99
        assert np.abs(beta_hat - planted).max() < 0.1


def _band_power(data, fs):
    f, P = welch(data, fs=fs, nperseg=512, axis=0)
    return {b: np.log10(np.trapezoid(P[(f >= lo) & (f < hi)], f[(f >= lo) & (f < hi)], axis=0))
            for b, (lo, hi) in BAND_EDGES.items()}


def test_openbci_text_parses_with_pandas(written):
    sim, _, man = written
    path = man[man["modality"] == "eeg"]["path"].iloc[0]
    with open(path) as f:
        header = [next(f) for _ in range(4)]
    assert header[0].startswith("%OpenBCI") and "250 Hz" in header[2]
    df = pd.read_csv(path, comment="%", skipinitialspace=True)
    exg = df[[f"EXG Channel {c}" for c in range(8)]].to_numpy()
    assert exg.shape == (20 * 250, 8) and df["Sample Index"].max() == 255
    bp = _band_power(exg, 250.0)
    r = man[man["modality"] == "eeg"].iloc[0]
    planted = next(m.measure for m in sim.study.maps[("eeg", r["task"], "alpha_log_abs")]
                   if m.subject == r["subject"] and m.session == r["session"])
    assert np.corrcoef(bp["alpha"], planted)[0, 1] > 0.9 and abs((bp["alpha"] - planted).mean()) < 0.15


def test_openbci_roundtrip_through_eeg_reader(written):
    eeg = pytest.importorskip("precisionwear.eeg")
    if not hasattr(eeg, "read_openbci"):
        pytest.skip("precisionwear.eeg.read_openbci not available")
    sim, _, man = written
    for r in man[man["modality"] == "eeg"].itertuples():
        rec = eeg.read_openbci(r.path)
        assert rec.fs == 250.0 and rec.data.shape == (5000, 8)
        bp = _band_power(rec.data, rec.fs)
        for band in sim.truth.config.brain.eeg_bands:
            planted = next(m.measure for m in sim.study.maps[("eeg", r.task, f"{band}_log_abs")]
                           if m.subject == r.subject and m.session == r.session)
            assert np.corrcoef(bp[band], planted)[0, 1] > 0.8, (r.path, band)


def test_wristband_roundtrip_through_io_reader(written):
    io = pytest.importorskip("precisionwear.io")
    if not hasattr(io, "read_wristband"):
        pytest.skip("precisionwear.io.read_wristband not available")
    sim, root, _ = written
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        read = io.read_wristband(root / "1002" / "wristband", preset="fitbit", subject="1002")
    m = _same(_streams(sim, "1002", "wristband"), read)
    assert (m["_merge"] == "both").all()
    assert np.allclose(m["value_sim"], m["value_read"])


def test_ema_roundtrip_through_io_reader(written):
    io = pytest.importorskip("precisionwear.io")
    if not hasattr(io, "read_ema"):
        pytest.skip("precisionwear.io.read_ema not available")
    sim, root, _ = written
    for sid in ("1001", "1002", "1003"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            read = io.read_ema(root / sid / "ema" / f"{sid}_ema_export.csv")
        m = _same(_streams(sim, sid, "ema"), read)
        assert (m["_merge"] == "both").all(), sid
        assert np.allclose(m["value_sim"], m["value_read"])
