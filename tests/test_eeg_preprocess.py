import warnings

import numpy as np
import pytest
from scipy import signal

from precisionwear.eeg import (ArtefactWarning, EEGRecording, MainsWarning, ReferenceWarning, bandpass,
                               detect_bad_channels, detect_mains, flag_artefacts, get_montage, notch, preprocess,
                               rereference)
from helpers_eeg import cohort

FS = 250.0


def _line_power(x, f0, fs=FS):
    f, P = signal.welch(x, fs=fs, nperseg=int(4 * fs), axis=0)
    return P[np.abs(f - f0) <= 0.5].max()


def test_bandpass_is_zero_phase():
    t = np.arange(int(20 * FS)) / FS
    x = np.sin(2 * np.pi * 10 * t)
    y = bandpass(x, FS, 1, 45)
    mid = slice(1000, -1000)
    lag = np.argmax(signal.correlate(y[mid], x[mid], mode="full")) - (x[mid].size - 1)
    assert lag == 0
    assert np.allclose(y[mid], x[mid], atol=0.01)


def test_wrong_mains_leaves_interference_and_warns():
    rng = np.random.default_rng(0)
    t = np.arange(int(60 * FS)) / FS
    x = (rng.normal(0, 5, (t.size, 4)) + 40 * np.sin(2 * np.pi * 50 * t)[:, None]
         + 10 * np.sin(2 * np.pi * 100 * t)[:, None])
    assert detect_mains(x, FS) == 50.0
    right, wrong = notch(x, FS, 50.0), notch(x, FS, 60.0)
    assert _line_power(right[:, 0], 50) < 1e-3 * _line_power(x[:, 0], 50)
    assert _line_power(right[:, 0], 100) < 1e-3 * _line_power(x[:, 0], 100)        # harmonic removed too
    assert _line_power(wrong[:, 0], 50) > 0.9 * _line_power(x[:, 0], 50)
    rec = EEGRecording(x, FS, list("abcd"))
    with pytest.warns(MainsWarning, match="Use mains=50"):
        preprocess(rec, mains=60.0, band=None, min_clean_seconds=0)


def test_references():
    m = get_montage("around-ear")
    rng = np.random.default_rng(1)
    common = rng.normal(size=(2000, 1))
    rec = EEGRecording(rng.normal(size=(2000, 8)) + 5 * common, 250, list(m.labels), montage=m)
    with pytest.warns(ReferenceWarning):
        avg = rereference(rec, "average")
    assert np.allclose(avg.data.mean(axis=1), 0)
    linked = rereference(rec, "linked")
    expected = rec.data - (rec.data[:, :4].mean(1) + rec.data[:, 4:].mean(1))[:, None] / 2
    assert np.allclose(linked.data, expected) and "linked" in linked.history[-1]
    with pytest.raises(ValueError, match="linked"):
        rereference(EEGRecording(rec.data, 250, [f"c{k}" for k in range(8)]), "linked")


def test_bad_channels_flat_wild_and_noisy():
    rng = np.random.default_rng(2)
    x = rng.normal(0, 10, (int(30 * FS), 8))
    x = bandpass(x, FS, 1, 25)                       # EEG-like: little above 30 Hz
    x[:, 1] = 0.01                                   # disconnected
    x[:, 4] *= 40                                    # wildly variable
    x[:, 6] = rng.normal(0, 10, x.shape[0])          # broadband (muscle-like) noise
    rep = detect_bad_channels(x, FS)
    assert list(np.flatnonzero(rep.bad)) == [1, 4, 6]
    assert rep.flat[1] and rep.outlier[4] and rep.noisy[6]


def test_artefact_flags_recover_planted_windows_and_report_fraction():
    rec = cohort(n_subjects=1, n_sessions=1, duration=100, fs=FS, rng=3)[0]
    x = rec.data.copy()
    blinks = [10, 40, 41, 70]                        # seconds
    for s in blinks:
        i = int(s * FS)
        x[i:i + int(0.4 * FS), :2] += 300 * np.hanning(int(0.4 * FS))[:, None]
    x[int(85 * FS):int(86 * FS), 5] = 0.0            # contact lost for a second
    rep = flag_artefacts(rec.replace(data=x))
    flagged = set(rep.windows.start[rep.windows.flagged].astype(int))
    assert flagged == set(blinks) | {85}
    assert rep.windows.amplitude.sum() == len(blinks) and rep.windows.flatline.sum() == 1
    assert rep.fraction_kept == pytest.approx(1 - 5 / 100)


def test_preprocess_flags_not_deletes_and_refuses_twice():
    rec = cohort(n_subjects=1, n_sessions=1, duration=90, fs=FS, rng=4)[0]
    x = rec.data.copy()
    x[int(20 * FS):int(20.3 * FS)] += 500
    with warnings.catch_warnings():
        warnings.simplefilter("error", ArtefactWarning)
        out = preprocess(rec.replace(data=x), mains=50, reference="average" if rec.n_channels >= 16 else "none")
    assert out.n_samples == rec.n_samples
    # the filter spreads a 0.3 s artefact over a few seconds; those are flagged too
    assert out.artefact.sum() > 0 and 0.85 < out.meta["fraction_kept"] < 1
    assert any("notch" in h for h in out.history) and any("band-pass" in h for h in out.history)
    with pytest.raises(ValueError, match="already preprocessed"):
        preprocess(out)


def test_too_little_clean_data_warns():
    rec = cohort(n_subjects=1, n_sessions=1, duration=30, fs=FS, rng=5)[0]
    with pytest.warns(ArtefactWarning, match="only"):
        preprocess(rec)
