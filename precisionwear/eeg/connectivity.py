"""Epoch-based EEG connectivity, with every measure labelled by what it survives.

Volume conduction is the problem this module is organised around. One
cortical source reaches many electrodes at once, with no delay. Any measure
that counts zero-lag coupling therefore reports "connectivity" between
electrodes that merely see the same source -- and because head geometry is
individual and stable, that spurious pattern is stable within a person and
different between people. It looks exactly like a reliable individual
connectome, and fingerprinting rewards it.

Instantaneous mixing has a signature: it only ever adds a *real* component to
the cross-spectrum (zero phase lag). Measures built on the imaginary part, or
on the sign of the phase lag, discard it:

==========  ==========================================  ======
measure     what it is                                  robust
==========  ==========================================  ======
coh         magnitude of coherency                      no
plv         phase-locking value                         no
aec         amplitude-envelope correlation              no
imcoh       imaginary part of coherency (signed)        yes
pli         phase-lag index                             yes
wpli        weighted PLI, debiased estimator            yes
aec_orth    envelope correlation after orthogonalising  yes*
==========  ==========================================  ======

\\* pairwise orthogonalisation removes zero-lag leakage of the *seed* signal;
with several mixed sources some leakage of their envelopes can remain
("ghost" interactions), so it is the weakest of the robust set.

The default everywhere is ``wpli``: its debiased estimator has expectation
zero under pure mixing whatever the number of epochs, so its noise floor does
not depend on head geometry.

Every robust measure pays for its robustness by being blind to genuine
zero-lag synchrony. That is the right trade for anything about individuals.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import signal

from ..errors import PrecisionwearWarning
from .features import BANDS, InsufficientDataError, band_range, epoch_array
from .preprocess import bandpass
from .recording import EEGRecording
from .synthetic import simulate_recording, simulate_sources


class VolumeConductionWarning(PrecisionwearWarning):
    """A measure that counts zero-lag coupling was used where individual differences matter."""


@dataclass(frozen=True)
class ConnMeasure:
    """One connectivity measure and how far to trust it.

    ``robust`` is True when instantaneous (zero-lag) mixing cannot by itself
    produce a non-zero expected value. ``signed`` measures are antisymmetric
    (``M[a, b] == -M[b, a]``): the sign says which channel leads.
    """
    name: str
    label: str
    robust: bool
    signed: bool
    family: str
    notes: str


MEASURES: dict[str, ConnMeasure] = {m.name: m for m in (
    ConnMeasure("coh", "coherence", False, False, "spectral",
                "Magnitude of coherency, averaged over the band. Counts the real (zero-lag) part, so volume "
                "conduction is reported as connectivity. For comparison with older work only."),
    ConnMeasure("imcoh", "imaginary coherence", True, True, "spectral",
                "Imaginary part of band-averaged coherency (Nolte et al., 2004). Instantaneous mixing is "
                "purely real, so it cancels. Kept signed: taking the magnitude would turn its estimation noise, "
                "whose size depends on the real coherence and hence on head geometry, into a positive bias "
                "with a geometric pattern."),
    ConnMeasure("plv", "phase-locking value", False, False, "spectral",
                "Consistency of the phase difference across epochs, whatever its value; zero-lag mixing "
                "counts fully."),
    ConnMeasure("pli", "phase-lag index", True, False, "spectral",
                "Consistency of the sign of the phase difference (Stam et al., 2007). Zero-lag differences "
                "carry no sign. Biased upward with few epochs, but the bias does not depend on geometry."),
    ConnMeasure("wpli", "weighted phase-lag index (debiased)", True, False, "spectral",
                "Debiased squared weighted PLI (Vinck et al., 2011): unbiased for zero under no lagged "
                "coupling, can be slightly negative. The default."),
    ConnMeasure("aec", "amplitude-envelope correlation", False, False, "envelope",
                "Pearson correlation of band-limited Hilbert envelopes. Mixing makes envelopes covary."),
    ConnMeasure("aec_orth", "orthogonalised amplitude-envelope correlation", True, False, "envelope",
                "Envelope correlation after removing the zero-lag projection of each signal on the other "
                "(Hipp et al., 2012), symmetrised. Removes direct leakage; with several mixed sources some "
                "envelope leakage can survive."),
)}


def robust_measures() -> list[str]:
    """Names of the measures flagged robust to volume conduction."""
    return [k for k, m in MEASURES.items() if m.robust]


def measure_catalogue() -> pd.DataFrame:
    """The catalogue as a table, robust measures first."""
    df = pd.DataFrame([vars(m) for m in MEASURES.values()])
    return df.sort_values("robust", ascending=False, kind="stable").reset_index(drop=True)


@dataclass
class Connectivity:
    """One channel-by-channel matrix in one band.

    ``matrix`` has NaN on the diagonal and in every row/column of a bad
    channel. ``n_epochs`` and ``clean_seconds`` say how much data it rests on;
    connectome reliability is known to keep improving with tens of minutes of
    data, so a few minutes give a noisy matrix and that is a property of the
    data, not of the estimator.
    """
    matrix: np.ndarray
    measure: ConnMeasure
    band: str
    frequency: tuple[float, float]
    channels: list[str]
    n_epochs: int
    clean_seconds: float

    def edges(self) -> pd.DataFrame:
        """Upper triangle as a tidy table (``a``, ``b``, ``value``)."""
        i, j = np.triu_indices(len(self.channels), 1)
        return pd.DataFrame({"a": np.array(self.channels)[i], "b": np.array(self.channels)[j],
                             "value": self.matrix[i, j]})


# ---------------------------------------------------------------------------
# estimators
# ---------------------------------------------------------------------------
def _band_spectra(E: np.ndarray, fs: float, frequency: tuple[float, float]) -> np.ndarray:
    """Fourier coefficients of Hann-tapered epochs in the band: (n_epochs, n_freq, n_channels)."""
    n = E.shape[1]
    f = np.fft.rfftfreq(n, 1 / fs)
    sel = (f >= frequency[0]) & (f <= frequency[1])
    if not sel.any():
        raise ValueError(f"no frequency bin in {frequency} Hz with {n / fs:g} s epochs at {fs:g} Hz")
    win = signal.windows.hann(n, sym=False)[None, :, None]
    return np.fft.rfft((E - E.mean(axis=1, keepdims=True)) * win, axis=1)[:, sel, :]


def _spectral(Z: np.ndarray, name: str) -> np.ndarray:
    """One spectral measure from band Fourier coefficients."""
    if name in ("coh", "imcoh"):
        S = np.einsum("efa,efb->fab", Z, Z.conj()) / Z.shape[0]
        p = np.real(np.einsum("faa->fa", S))
        C = S / np.sqrt(p[:, :, None] * p[:, None, :])
        # coherency is averaged over bins before taking the part we keep, so
        # the sign of imcoh (who leads) is preserved across the band
        return np.abs(C).mean(axis=0) if name == "coh" else np.imag(C.mean(axis=0))
    if name == "plv":
        U = Z / np.maximum(np.abs(Z), 1e-30)
        return np.abs(np.einsum("efa,efb->fab", U, U.conj()) / Z.shape[0]).mean(axis=0)
    X = np.imag(Z[:, :, :, None] * Z[:, :, None, :].conj())           # (e, f, a, b)
    if name == "pli":
        return np.abs(np.sign(X).mean(axis=0)).mean(axis=0)
    if name == "wpli":
        s, s2, sa = X.sum(axis=0), (X ** 2).sum(axis=0), np.abs(X).sum(axis=0)
        w = (s ** 2 - s2) / np.maximum(sa ** 2 - s2, 1e-30)
        return w.mean(axis=0)
    raise KeyError(name)


def _orthogonalise(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Part of analytic signal ``y`` orthogonal to ``x`` at each instant (Hipp et al., 2012)."""
    return np.imag(y * x.conj() / np.maximum(np.abs(x), 1e-30))


def _corr_columns(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    A = (A - A.mean(axis=0)) / A.std(axis=0)
    B = (B - B.mean(axis=0)) / B.std(axis=0)
    return (A * B).mean(axis=0)


def _envelope(rec: EEGRecording, frequency: tuple[float, float], name: str, epoch: float,
              starts: np.ndarray) -> np.ndarray:
    """AEC or orthogonalised AEC over the samples of the clean epochs."""
    A = signal.hilbert(bandpass(rec.data, rec.fs, *frequency), axis=0)
    n = int(round(epoch * rec.fs))
    keep = np.zeros(rec.n_samples, bool)
    keep[(starts[:, None] + np.arange(n)).ravel()] = True
    edge = int(round(rec.fs / max(frequency[0], 1.0)))     # filter/Hilbert edge effects
    keep[:edge] = keep[-edge:] = False
    A = A[keep]
    C = A.shape[1]
    if name == "aec":
        return np.corrcoef(np.abs(A), rowvar=False)
    M = np.full((C, C), np.nan)
    env = np.abs(A)
    for a in range(C):
        others = np.flatnonzero(np.arange(C) != a)
        orth = np.abs(_orthogonalise(A[:, [a]], A[:, others]))   # each other channel orthogonalised to a
        M[a, others] = _corr_columns(np.repeat(env[:, [a]], others.size, axis=1), orth)
    return (M + M.T) / 2


def connectivity(rec: EEGRecording, measure: str = "wpli", band: str | tuple[float, float] = "alpha", *,
                 epoch: float = 2.0, overlap: float = 0.5, min_epochs: int = 20,
                 bands: Mapping[str, tuple[float, float]] = BANDS) -> Connectivity:
    """Channel-by-channel connectivity in one band, from clean epochs only.

    Parameters
    ----------
    rec : EEGRecording
        Preferably preprocessed; only epochs with no flagged sample are used
        and bad channels come back as NaN rows/columns.
    measure : str
        A key of :data:`MEASURES`. Default ``'wpli'``.
    band : str or (low, high)
    epoch, overlap : float
        Epoch length (s) and overlap. Spectral measures average over epochs,
        so their noise floor falls with the epoch count; 2 s gives 0.5 Hz
        resolution, enough to resolve the alpha band.
    min_epochs : int
        Fewer clean epochs raise :class:`~precisionwear.eeg.features.InsufficientDataError`.
    """
    return connectivity_set(rec, [measure], [band], epoch=epoch, overlap=overlap, min_epochs=min_epochs,
                            band_table=bands)[(measure, band_range(band, bands)[0])]


def connectivity_set(rec: EEGRecording, measures: Iterable[str] = ("wpli",),
                     bands: Iterable[str | tuple[float, float]] = ("alpha",), *, epoch: float = 2.0,
                     overlap: float = 0.5, min_epochs: int = 20,
                     band_table: Mapping[str, tuple[float, float]] = BANDS) -> dict[tuple[str, str], Connectivity]:
    """Several measures x bands for one recording, sharing the epoching and FFT.

    ``bands`` are names in ``band_table`` or explicit ``(low, high)`` ranges.
    Returns a dict keyed ``(measure, band_name)``.
    """
    measures = list(measures)
    unknown = [m for m in measures if m not in MEASURES]
    if unknown:
        raise KeyError(f"unknown measure(s) {unknown}; known: {list(MEASURES)}")
    starts = rec.clean_epochs(epoch, overlap)
    if starts.size < min_epochs:
        raise InsufficientDataError(
            f"{rec.subject or 'recording'} {rec.session}: {starts.size} clean {epoch:g} s epochs; {min_epochs} "
            "needed for a stable cross-spectrum. Record longer or loosen the artefact thresholds.")
    E = epoch_array(rec, epoch, overlap)
    good = rec.good
    out: dict[tuple[str, str], Connectivity] = {}
    for band in bands:
        name, rng_hz = band_range(band, band_table)
        Z = _band_spectra(E, rec.fs, rng_hz) if any(MEASURES[m].family == "spectral" for m in measures) else None
        for m in measures:
            M = _spectral(Z, m) if MEASURES[m].family == "spectral" else _envelope(rec, rng_hz, m, epoch, starts)
            M = np.array(M, float)
            M[~good, :] = M[:, ~good] = np.nan
            np.fill_diagonal(M, np.nan)
            out[(m, name)] = Connectivity(M, MEASURES[m], name, rng_hz, list(rec.channels), int(starts.size),
                                          float(rec.clean.sum() / rec.fs))
    return out


def volume_conduction_check(measures: Sequence[str] | None = None, *, fs: float = 250.0, duration: float = 120.0,
                            n_channels: int = 6, lag: float = 0.025, rng: int | np.random.Generator = 0
                            ) -> pd.DataFrame:
    """Each measure on pure instantaneous mixing versus genuine lagged coupling.

    Scenario ``mixing``: one alpha-rich source projected with no delay to
    ``n_channels`` electrodes, plus independent sensor noise -- the electrodes
    share a source and nothing else. Scenario ``lagged``: two independent
    sources, the second receiving a copy of the first's alpha ``lag`` seconds
    later (a quarter alpha cycle by default), each seen by its own electrodes.

    Returns one row per measure: mean absolute off-diagonal value under
    mixing, mean absolute value across the coupled pairs under lagged
    coupling, and the ``robust`` flag. A robust measure should be near zero in
    the first column and clearly non-zero in the second; a vulnerable one is
    large in both, which is the point -- by itself it cannot tell the
    scenarios apart.
    """
    rng = np.random.default_rng(rng)
    measures = list(MEASURES) if measures is None else list(measures)
    n = int(duration * fs)
    w = np.linspace(1.0, 0.4, n_channels)[:, None]
    mix = simulate_recording(w, simulate_sources(n, fs, 1, rng), fs, rng, noise_uv=2.0)
    half = n_channels // 2
    L = np.zeros((n_channels, 2))
    L[:half, 0] = 1.0
    L[half:, 1] = 1.0
    lagged = simulate_recording(L, simulate_sources(n, fs, 2, rng, coupling=[(0, 1, lag, 2.0)]), fs, rng,
                                noise_uv=2.0)
    a = connectivity_set(mix, measures, ["alpha"])
    b = connectivity_set(lagged, measures, ["alpha"])
    cross = np.zeros((n_channels, n_channels), bool)
    cross[:half, half:] = cross[half:, :half] = True
    off = ~np.eye(n_channels, dtype=bool)
    return pd.DataFrame([{"measure": m, "robust": MEASURES[m].robust,
                          "mixing": float(np.nanmean(np.abs(a[(m, "alpha")].matrix[off]))),
                          "lagged": float(np.nanmean(np.abs(b[(m, "alpha")].matrix[cross])))}
                         for m in measures])
