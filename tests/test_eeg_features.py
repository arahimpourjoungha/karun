import warnings

import numpy as np
import pytest

from precisionwear.eeg import EEGRecording, InsufficientDataError, get_montage, preprocess, spectral_features
from precisionwear.eeg.synthetic import oscillation, pink_noise
from helpers_eeg import single_channel

FS = 250.0


def _clean(rec):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return preprocess(rec, mains=None, min_clean_seconds=0)


@pytest.mark.parametrize("planted", [9.0, 10.5, 12.0])
def test_peak_alpha_frequency_recovered(planted):
    f = spectral_features(_clean(single_channel(alpha_hz=planted, rng=int(planted * 10))))
    assert f.channels.paf[0] == pytest.approx(planted, abs=0.3)


def test_no_alpha_peak_gives_nan_not_band_centre():
    f = spectral_features(_clean(single_channel(alpha_hz=None, rng=1)))
    assert np.isnan(f.channels.paf[0])


@pytest.mark.parametrize("planted", [1.0, 1.5, 2.0])
def test_aperiodic_exponent_recovered(planted):
    f = spectral_features(_clean(single_channel(exponent=planted, alpha_amp=1.0, rng=int(planted * 7))))
    assert f.channels.aperiodic_exponent[0] == pytest.approx(planted, abs=0.15)


def test_relative_power_and_band_power_scale():
    rec = _clean(single_channel(rng=2))
    f = spectral_features(rec)
    assert f.power.relative.sum() == pytest.approx(1.0)
    assert f.power.set_index("band").relative.idxmax() in ("alpha", "delta")
    # doubling the amplitude quadruples absolute power and leaves relative power alone
    g = spectral_features(rec.replace(data=2 * rec.data))
    np.testing.assert_allclose(g.power.absolute, 4 * f.power.absolute, rtol=1e-6)
    np.testing.assert_allclose(g.power.relative, f.power.relative, rtol=1e-6)


def _two_sided(montage, right_gain, rng=0, duration=90.0):
    g = np.random.default_rng(rng)
    m = get_montage(montage)
    n = int(duration * FS)
    gain = np.where(np.array(m.side) == "R", right_gain, 1.0)
    alpha = 2.0 * oscillation(n, FS, 10.0, g, m.n_channels) * gain
    x = 5 * (pink_noise(n, 1.5, g, m.n_channels) + alpha)
    return EEGRecording(x, FS, list(m.labels), montage=m, subject="s", session="1")


def test_frontal_alpha_asymmetry_sign_and_size():
    # right alpha amplitude x1.5 -> alpha power ratio > 1 -> ln(R) - ln(L) > 0
    f = spectral_features(_clean(_two_sided("headband", 1.5)))
    long = f.to_long().set_index("measure").value
    assert long["faa"] > 0.3
    assert "alpha_asym_Fp1_Fp2" in long and "alpha_asym_ear" not in long
    g = spectral_features(_clean(_two_sided("headband", 1.0, rng=1)))
    assert abs(g.to_long().set_index("measure").value["faa"]) < 0.1


def test_ear_asymmetry_is_not_called_faa():
    long = spectral_features(_clean(_two_sided("around-ear", 1.5))).to_long().set_index("measure").value
    assert "faa" not in long and long["alpha_asym_ear"] > 0.3


def test_features_ignore_flagged_windows_and_bad_channels():
    rec = _clean(_two_sided("headband", 1.0, rng=3))
    base = spectral_features(rec)
    x = rec.data.copy()
    hit = slice(int(30 * FS), int(40 * FS))
    x[hit] += 400 * np.sin(np.linspace(0, 60 * np.pi, x[hit].shape[0]))[:, None]
    art = rec.artefact.copy()
    art[hit] = True
    bad = np.array([False, True, False, False])
    out = spectral_features(rec.replace(data=x, artefact=art, bad_channels=bad))
    p0, p1 = base.power.set_index(["channel", "band"]), out.power.set_index(["channel", "band"])
    ok = p1.absolute.notna()
    assert np.allclose(p1.absolute[ok], p0.absolute[ok], rtol=0.2)     # artefact did not leak in
    assert p1.loc["Fp1"].absolute.isna().all()
    assert not out.to_long().measure.str.endswith("_Fp1").any()


def test_insufficient_clean_data_raises():
    rec = _clean(single_channel(duration=20, rng=4))
    with pytest.raises(InsufficientDataError):
        spectral_features(rec.replace(artefact=np.ones(rec.n_samples, bool)))
