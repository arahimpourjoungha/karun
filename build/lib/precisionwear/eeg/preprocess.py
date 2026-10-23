"""Filtering, re-referencing, bad-channel detection and artefact flagging.

The order in :func:`preprocess` is deliberate: bad channels are found on the
raw signal (a flat or disconnected electrode is most obvious before
filtering), they are excluded from the reference (one dead channel in an
average reference contaminates every other channel), and artefacts are
flagged last on the signal that the features will actually be computed from.

Nothing is deleted. Artefacts become a per-sample mask and bad channels a
per-channel mask; :mod:`~precisionwear.eeg.features` and
:mod:`~precisionwear.eeg.connectivity` use only clean epochs of good channels.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import signal

from ..errors import PrecisionwearWarning
from .recording import EEGRecording


class ArtefactWarning(PrecisionwearWarning):
    """Too little clean data survives for stable estimates."""


class ReferenceWarning(PrecisionwearWarning):
    """A re-reference was requested that the montage cannot support well."""


class MainsWarning(PrecisionwearWarning):
    """The notch frequency does not match the line noise present in the data."""


# ---------------------------------------------------------------------------
# filters
# ---------------------------------------------------------------------------
def bandpass(x: np.ndarray, fs: float, low: float | None = 1.0, high: float | None = 45.0,
             order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth band-pass along axis 0.

    Run forwards and backwards (``sosfiltfilt``), so the passband has no
    phase distortion -- a requirement for every phase-based connectivity
    measure -- and the effective order doubles. ``high`` above 0.95 x Nyquist
    is dropped rather than raising.
    """
    nyq = fs / 2
    high = high if high is not None and high < 0.95 * nyq else None
    if low is not None and low <= 0:
        low = None
    if low is None and high is None:
        return np.asarray(x, float).copy()
    if low is not None and high is not None:
        sos = signal.butter(order, [low / nyq, high / nyq], btype="bandpass", output="sos")
    elif low is not None:
        sos = signal.butter(order, low / nyq, btype="highpass", output="sos")
    else:
        sos = signal.butter(order, high / nyq, btype="lowpass", output="sos")
    return signal.sosfiltfilt(sos, x, axis=0)


def notch(x: np.ndarray, fs: float, mains: float = 50.0, *, harmonics: bool = True,
          quality: float = 30.0) -> np.ndarray:
    """Remove mains interference at ``mains`` Hz and, optionally, its harmonics.

    ``mains`` is 50 Hz in most of the world and 60 Hz in the Americas and
    parts of Asia. Notching the wrong one removes a clean band and leaves the
    interference in place -- :func:`detect_mains` checks which one the data
    actually contain. A quality factor of 30 gives a stop band about 2 Hz wide
    at 50 Hz, narrow enough to leave neighbouring gamma intact.
    """
    y = np.asarray(x, float)
    freqs = mains * np.arange(1, 6 if harmonics else 2)
    for f0 in freqs[freqs < 0.95 * fs / 2]:
        b, a = signal.iirnotch(f0, quality, fs)
        y = signal.filtfilt(b, a, y, axis=0)
    return y


def detect_mains(x: np.ndarray, fs: float) -> float | None:
    """50, 60, or ``None``: which line frequency stands out of the spectrum.

    A line is declared when the power within 1 Hz of it exceeds ten times the
    median power of its 40-70 Hz neighbourhood. Needs fs > 140 Hz.
    """
    if fs <= 140:
        return None
    f, P = signal.welch(np.asarray(x, float), fs=fs, nperseg=min(len(x), int(4 * fs)), axis=0)
    P = P.mean(axis=1) if P.ndim == 2 else P
    hood = np.median(P[(f >= 40) & (f <= 70)])
    peak = {m: P[np.abs(f - m) <= 1].max() / max(hood, 1e-30) for m in (50.0, 60.0)}
    best = max(peak, key=peak.get)
    return best if peak[best] > 10 else None


# ---------------------------------------------------------------------------
# reference
# ---------------------------------------------------------------------------
def rereference(rec: EEGRecording, reference: str = "average") -> EEGRecording:
    """Re-reference to the ``'average'`` of good channels, a ``'linked'`` pair of sides, or ``'none'``.

    ``'average'`` over few channels is a poor reference: with 8 electrodes each
    is an eighth of the mean, and for a wearable whose channels share one
    region the average is mostly that region's signal, so subtracting it
    removes the very activity of interest. Below 16 good channels a
    :class:`ReferenceWarning` is raised (the operation still runs).

    ``'linked'`` subtracts the mean of the montage's two linked groups (for the
    10-20 layout the earlobes A1/A2, for the around-ear layout the two ears),
    each side weighted equally so neither hemisphere is privileged.
    """
    if reference == "none":
        return rec
    X, good = rec.data, rec.good
    if reference == "average":
        if good.sum() < 16:
            warnings.warn(f"average reference over only {good.sum()} channels: each contributes 1/{good.sum()} "
                          "of the reference, so local activity and any residual bad channel leak into all "
                          "channels.", ReferenceWarning, stacklevel=2)
        ref = X[:, good].mean(axis=1, keepdims=True)
        step = "average reference"
    elif reference == "linked":
        m = rec.montage
        if m is None or not m.linked:
            raise ValueError("a linked reference needs a montage that names its linked electrodes "
                             "(e.g. 10-20 earlobes, around-ear); this recording has none.")
        groups = [[rec.channels.index(c) for c in g if c in rec.channels and good[rec.channels.index(c)]]
                  for g in m.linked]
        if not all(groups):
            raise ValueError(f"linked reference: one side of {m.linked} has no good channel")
        ref = np.mean([X[:, g].mean(axis=1) for g in groups], axis=0)[:, None]
        step = "linked reference " + " / ".join("+".join(rec.channels[i] for i in g) for g in groups)
    else:
        raise ValueError(f"reference must be 'average', 'linked' or 'none'; got {reference!r}")
    return rec.replace(data=X - ref, history=rec.history + (step,))


# ---------------------------------------------------------------------------
# bad channels and artefacts
# ---------------------------------------------------------------------------
def _robust_z(v: np.ndarray, floor: float) -> np.ndarray:
    med = np.median(v)
    return (v - med) / max(1.4826 * np.median(np.abs(v - med)), floor)


def detect_bad_channels(x: np.ndarray, fs: float, *, flat_uv: float = 0.5, z: float = 5.0,
                        hf_fraction: float = 0.3) -> pd.DataFrame:
    """Flag channels that are flat, abnormally variable, or unusually dominated by high frequencies.

    Returns one row per channel with ``sd``, ``hf_fraction`` (power in 30-100 Hz
    over 0.5-100 Hz, mains lines excluded) and boolean ``flat``, ``outlier``,
    ``noisy`` and ``bad``.

    Both the variance and the high-frequency tests are *relative to the other
    channels* (robust z: median/MAD), because what counts as normal depends on
    the amplifier and the sampling rate, and because one wild channel inflates
    an ordinary SD enough to hide itself. A channel is ``noisy`` when its
    high-frequency share is ``z`` robust SDs above the others' *and* above
    ``hf_fraction``. The spread of log SD is floored at 0.3, so with the
    default ``z`` a channel must differ from the typical one by a factor of
    about 4.5 in SD: channels far from the active sources are legitimately
    quieter, and a montage with clustered channels has a very small natural
    spread. With fewer than four live channels the relative tests are
    skipped: there is no stable notion of "typical" to compare against.
    """
    x = np.asarray(x, float)
    sd = np.nanstd(x, axis=0)
    f, P = signal.welch(x, fs=fs, nperseg=min(len(x), int(2 * fs)), axis=0)
    # line noise is the notch's job, not a reason to discard a channel
    lines = np.concatenate([50.0 * np.arange(1, 6), 60.0 * np.arange(1, 5)])
    off_line = np.abs(f[:, None] - lines[None, :]).min(axis=1) > 2
    band = off_line & (f <= 100)
    hf = P[(f > 30) & band].sum(axis=0) / np.maximum(P[(f > 0.5) & band].sum(axis=0), 1e-30)
    flat = ~np.isfinite(sd) | (sd < flat_uv)
    outlier, noisy = np.zeros_like(flat), np.zeros_like(flat)
    live = ~flat
    if live.sum() >= 4:
        outlier[live] = np.abs(_robust_z(np.log(sd[live]), 0.3)) > z
        noisy[live] = (_robust_z(hf[live], 0.02) > z) & (hf[live] > hf_fraction)
    return pd.DataFrame({"sd": sd, "hf_fraction": hf, "flat": flat, "outlier": outlier, "noisy": noisy,
                         "bad": flat | outlier | noisy})


@dataclass
class ArtefactReport:
    """Which windows were flagged, and why.

    ``windows`` has one row per window: ``start``/``stop`` (s) and boolean
    ``amplitude``, ``flatline``, ``high_freq`` and ``flagged``.
    ``fraction_kept`` is the share of samples left unflagged.
    """
    windows: pd.DataFrame
    mask: np.ndarray
    fraction_kept: float
    clean_seconds: float


def flag_artefacts(rec: EEGRecording, *, window: float = 1.0, amplitude_uv: float = 150.0,
                   flat_uv: float = 0.5, hf_z: float = 5.0) -> ArtefactReport:
    """Flag windows of good channels by amplitude, flatline and high-frequency power.

    A window is flagged when, on any good channel,

    * peak-to-peak amplitude exceeds ``amplitude_uv`` (blinks, movement,
      electrode pops; cortical EEG rarely exceeds ~100 uV);
    * the SD falls below ``flat_uv`` (a lost contact reads as a flat line,
      which no spectral estimate should average in as "low power");
    * log power above 30 Hz is more than ``hf_z`` robust SDs above that
      channel's median window (muscle bursts).

    The high-frequency threshold is relative to the recording itself, so a
    recording that is noisy throughout is not flagged by it -- the
    bad-channel check is the guard for that.
    """
    n = max(2, int(round(window * rec.fs)))
    n_win = rec.n_samples // n
    if n_win == 0:
        raise ValueError(f"recording ({rec.duration:.2f} s) is shorter than one {window} s window")
    X = rec.data[: n_win * n][:, rec.good].reshape(n_win, n, -1)
    amp = (X.max(axis=1) - X.min(axis=1) > amplitude_uv).any(axis=1)
    flat = (X.std(axis=1) < flat_uv).any(axis=1)
    hp = bandpass(rec.data[: n_win * n][:, rec.good], rec.fs, low=30.0, high=None) \
        if rec.fs > 70 else np.zeros_like(X.reshape(n_win * n, -1))
    lp = np.log((hp.reshape(n_win, n, -1) ** 2).mean(axis=1) + 1e-12)
    med = np.median(lp, axis=0)
    mad = 1.4826 * np.median(np.abs(lp - med), axis=0)
    high = ((lp - med) / np.maximum(mad, 1e-6) > hf_z).any(axis=1)
    flagged = amp | flat | high
    mask = np.zeros(rec.n_samples, bool)
    mask[: n_win * n] = np.repeat(flagged, n)
    mask[n_win * n:] = True             # an incomplete tail window was not checked
    kept = float(np.mean(~mask))
    windows = pd.DataFrame({"start": np.arange(n_win) * n / rec.fs, "stop": (np.arange(n_win) + 1) * n / rec.fs,
                            "amplitude": amp, "flatline": flat, "high_freq": high, "flagged": flagged})
    return ArtefactReport(windows, mask, kept, float((~mask).sum() / rec.fs))


# ---------------------------------------------------------------------------
# the pipeline
# ---------------------------------------------------------------------------
def preprocess(rec: EEGRecording, *, band: tuple[float | None, float | None] | None = (1.0, 45.0),
               mains: float | None = 50.0, harmonics: bool = True, reference: str = "none",
               artefact_window: float = 1.0, amplitude_uv: float = 150.0, flat_uv: float = 0.5,
               hf_z: float = 5.0, min_clean_seconds: float = 60.0) -> EEGRecording:
    """Bad channels, notch, band-pass, reference, artefact flags -- in that order.

    Parameters
    ----------
    band : (low, high) or None
        Zero-phase band-pass in Hz. 1 Hz removes drift and most sweat
        artefact; 45 Hz keeps gamma below the 50 Hz line.
    mains : 50, 60 or None
        Notch frequency. A :class:`MainsWarning` is raised when the data
        carry the *other* line frequency, since then the notch is in the wrong
        place.
    reference : {'none', 'average', 'linked'}
        See :func:`rereference`.
    min_clean_seconds : float
        Below this much clean data an :class:`ArtefactWarning` is raised;
        band-power reliability drops steeply under about a minute.

    Returns
    -------
    EEGRecording
        Filtered copy with ``artefact`` and ``bad_channels`` set, the steps in
        ``history``, the artefact windows in ``meta['artefact_windows']`` and
        the bad-channel table in ``meta['bad_channel_report']``.
    """
    if rec.is_preprocessed:
        raise ValueError("this recording is already preprocessed; filtering twice is not idempotent")
    bad = detect_bad_channels(rec.data, rec.fs, flat_uv=flat_uv)
    if bad["bad"].any():
        names = [c for c, b in zip(rec.channels, bad["bad"]) if b]
        warnings.warn(f"bad channel(s) excluded from reference and features: {', '.join(names)}",
                      ArtefactWarning, stacklevel=2)
    X, steps = rec.data, list(rec.history)
    if mains is not None:
        live = ~bad["bad"].to_numpy()
        found = detect_mains(X[:, live], rec.fs) if live.any() else None
        if found is not None and found != mains:
            warnings.warn(f"the data contain {found:g} Hz line noise but the notch is at {mains:g} Hz; the "
                          f"interference will survive. Use mains={found:g}.", MainsWarning, stacklevel=2)
        X = notch(X, rec.fs, mains, harmonics=harmonics)
        steps.append(f"notch {mains:g} Hz" + (" + harmonics" if harmonics else ""))
    if band is not None:
        X = bandpass(X, rec.fs, *band)
        steps.append(f"band-pass {band[0]}-{band[1]} Hz (zero-phase)")
    out = rec.replace(data=X, bad_channels=bad["bad"].to_numpy(), history=tuple(steps))
    out = rereference(out, reference)
    rep = flag_artefacts(out, window=artefact_window, amplitude_uv=amplitude_uv, flat_uv=flat_uv, hf_z=hf_z)
    if rep.clean_seconds < min_clean_seconds:
        warnings.warn(f"{rec.subject or 'recording'} {rec.session}: only {rep.clean_seconds:.0f} s clean "
                      f"({100 * rep.fraction_kept:.0f}% kept); estimates from under {min_clean_seconds:g} s "
                      "are unstable.", ArtefactWarning, stacklevel=2)
    return out.replace(artefact=rep.mask,
                       history=out.history + (f"artefacts flagged ({100 * rep.fraction_kept:.1f}% kept)",),
                       meta={**out.meta, "artefact_windows": rep.windows, "fraction_kept": rep.fraction_kept,
                             "bad_channel_report": bad.assign(channel=rec.channels)})
