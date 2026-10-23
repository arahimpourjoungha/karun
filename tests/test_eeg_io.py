import numpy as np
import pandas as pd
import pytest

from precisionwear.eeg import (MONTAGES, EEGFormatError, EEGRecording, MontageWarning, TimingWarning,
                               get_montage, match_montage, read_eeg_csv, read_openbci)

FS = 250.0


def _openbci_text(n=500, n_ch=8, fs=FS, *, names=True, rate_line=True, marker_at=(100, 300), drop=1.0):
    rng = np.random.default_rng(0)
    exg = rng.normal(0, 10, (n, n_ch))
    t0 = 1_700_000_000.0
    stamps = t0 + np.arange(n) / (fs * drop)
    head = ["%OpenBCI Raw EXG Data", f"%Number of channels = {n_ch}"]
    if rate_line:
        head.append(f"%Sample Rate = {fs:g} Hz")
    head.append("%Board = OpenBCI_GUI$BoardCytonSerial")
    marker = np.zeros(n)
    for m in marker_at:
        marker[m:m + 5] = 7
    rows = []
    for i in range(n):
        vals = [str(i % 256)] + [f"{v:.4f}" for v in exg[i]] + ["0.01", "0.02", "0.98"]
        if names:
            vals += [f"{marker[i]:g}", f"{stamps[i]:.4f}", "2023-11-14 22:13:20.000"]
        else:
            vals += ["22:13:20.000", f"{stamps[i]:.4f}"]
        rows.append(", ".join(vals))
    lines = head[:]
    if names:
        lines.append(", ".join(["Sample Index"] + [f"EXG Channel {k}" for k in range(n_ch)]
                               + [f"Accel Channel {k}" for k in range(3)]
                               + ["Marker Channel", "Timestamp", "Timestamp (Formatted)"]))
    return "\n".join(lines + rows) + "\n", exg


def test_openbci_named_columns(tmp_path):
    text, exg = _openbci_text()
    p = tmp_path / "OpenBCI-RAW-test.txt"
    p.write_text(text)
    rec = read_openbci(p, montage="around-ear", subject="A", session="2")
    assert rec.fs == FS and rec.n_channels == 8 and rec.n_samples == 500
    np.testing.assert_allclose(rec.data, exg, atol=1e-4)
    assert rec.channels == list(get_montage("around-ear").labels)
    assert rec.meta["accel"].shape == (500, 3) and rec.meta["board"].endswith("CytonSerial")
    assert rec.start == pd.Timestamp(1_700_000_000.0, unit="s")
    np.testing.assert_allclose(rec.events.onset, [100 / FS, 300 / FS])
    assert list(rec.events.code) == [7, 7]


def test_openbci_positional_rows_without_names(tmp_path):
    text, exg = _openbci_text(names=False)
    p = tmp_path / "old.txt"
    p.write_text(text)
    rec = read_openbci(p)
    np.testing.assert_allclose(rec.data, exg, atol=1e-4)
    assert rec.channels[0] == "EXG0" and rec.montage is None and rec.start is not None


def test_openbci_refuses_to_guess_sample_rate(tmp_path):
    text, _ = _openbci_text(rate_line=False)
    p = tmp_path / "norate.txt"
    p.write_text(text)
    with pytest.raises(EEGFormatError, match="sample rate"):
        read_openbci(p)
    with pytest.warns(TimingWarning):          # an explicit rate that the timestamps contradict
        assert read_openbci(p, fs=200.0).fs == 200.0


def test_openbci_dropped_samples_warn(tmp_path):
    text, _ = _openbci_text(drop=0.9)        # timestamps run 10% slow -> implies 225 Hz
    p = tmp_path / "drop.txt"
    p.write_text(text)
    with pytest.warns(TimingWarning):
        rec = read_openbci(p)
    assert rec.meta["timestamp_fs"] == pytest.approx(225, rel=0.01)


def test_openbci_montage_count_mismatch_warns(tmp_path):
    text, _ = _openbci_text()
    p = tmp_path / "x.txt"
    p.write_text(text)
    with pytest.warns(MontageWarning):
        rec = read_openbci(p, montage="headband")
    assert rec.montage is None


def test_csv_named_electrodes_and_time_column(tmp_path):
    rng = np.random.default_rng(1)
    t = np.arange(1000) / 128.0
    df = pd.DataFrame(rng.normal(size=(1000, 2)), columns=["o1", "O2"]).assign(time=t)
    p = tmp_path / "eeg.csv"
    df.to_csv(p, index=False)
    rec = read_eeg_csv(p, time_column="time")
    assert rec.fs == pytest.approx(128.0)
    assert rec.channels == ["O1", "O2"] and rec.montage.side == ("L", "R")
    with pytest.raises(EEGFormatError, match="never assumed"):
        read_eeg_csv(p)


def test_montage_catalogue_geometry():
    for m in MONTAGES.values():
        np.testing.assert_allclose(np.linalg.norm(m.positions, axis=1), 1, atol=1e-9)
        side = dict(zip(m.labels, m.side))
        pos = dict(zip(m.labels, m.positions))
        for l, r in m.pairs:
            assert side[l] == "L" and side[r] == "R"
            assert pos[l][0] < 0 < pos[r][0]                      # left has negative x
            np.testing.assert_allclose(pos[l] * [-1, 1, 1], pos[r], atol=1e-9)   # mirror images
    assert get_montage("10-20").frontal_pairs()[0] == ("F3", "F4")
    assert get_montage("around-ear").frontal_pairs() == ()
    assert match_montage(["T3", "T4"]).labels == ("T7", "T8")


def test_recording_validates_shapes():
    with pytest.raises(ValueError, match="labels"):
        EEGRecording(np.zeros((10, 2)), 100, ["a"])
    with pytest.raises(ValueError, match="positive"):
        EEGRecording(np.zeros((10, 1)), 0, ["a"])
    rec = EEGRecording(np.zeros((1000, 1)), 100, ["a"], artefact=np.r_[np.zeros(500, bool), np.ones(500, bool)])
    assert np.all(rec.clean_epochs(1.0, 0.0) == [0, 100, 200, 300, 400])
