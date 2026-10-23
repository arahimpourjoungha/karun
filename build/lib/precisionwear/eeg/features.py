"""Per-session spectral features, computed on clean epochs of good channels only.

One power spectrum per channel per session is estimated by averaging Hann-
windowed periodograms over every artefact-free epoch (Welch's method restricted
to clean data). Everything else -- band power, peak alpha frequency, alpha
asymmetry, the aperiodic exponent -- is read off that spectrum, so all features
of a session rest on exactly the same data.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import numpy as np
import pandas as pd
from scipy import ndimage, signal, stats

from ..errors import InsufficientDataError as _InsufficientData
from .recording import EEGRecording

BANDS: dict[str, tuple[float, float]] = {
    "delta": (1.0, 4.0), "theta": (4.0, 8.0), "alpha": (8.0, 13.0), "beta": (13.0, 30.0), "gamma": (30.0, 45.0),
}


class InsufficientDataError(_InsufficientData):
    """Too few clean epochs to estimate a spectrum or a connectivity matrix."""


def band_range(band: str | tuple[float, float], bands: Mapping[str, tuple[float, float]] = BANDS
               ) -> tuple[str, tuple[float, float]]:
    """``(name, (low, high))`` for a band name or an explicit range."""
    if isinstance(band, str):
        try:
            return band, tuple(bands[band])
        except KeyError:
            raise KeyError(f"unknown band {band!r}; known: {list(bands)}") from None
    lo, hi = map(float, band)
    return f"{lo:g}-{hi:g}Hz", (lo, hi)


def epoch_array(rec: EEGRecording, length: float, overlap: float = 0.5, *, min_epochs: int = 1) -> np.ndarray:
    """Clean epochs as an array (n_epochs, n_samples_per_epoch, n_channels).

    Raises :class:`InsufficientDataError` with fewer than ``min_epochs``.
    """
    starts = rec.clean_epochs(length, overlap)
    if starts.size < min_epochs:
        raise InsufficientDataError(
            f"{rec.subject or 'recording'} {rec.session}: {starts.size} clean {length:g} s epoch(s); "
            f"{min_epochs} needed. Loosen the artefact thresholds or record longer.")
    n = int(round(length * rec.fs))
    return rec.data[starts[:, None] + np.arange(n)[None, :]]


def clean_psd(rec: EEGRecording, *, epoch: float = 4.0, overlap: float = 0.5,
              min_epochs: int = 5) -> tuple[np.ndarray, np.ndarray, int]:
    """Frequencies, PSD (n_freq, n_channels) in uV^2/Hz, and the number of epochs averaged."""
    E = epoch_array(rec, epoch, overlap, min_epochs=min_epochs)
    f, P = signal.periodogram(E, fs=rec.fs, window="hann", detrend="constant", axis=1)
    return f, P.mean(axis=0), E.shape[0]


def band_power(f: np.ndarray, P: np.ndarray, band: tuple[float, float]) -> np.ndarray:
    """Power in ``[low, high)`` Hz per channel (uV^2): the PSD summed times the bin width."""
    m = (f >= band[0]) & (f < band[1])
    return P[m].sum(axis=0) * (f[1] - f[0])


def aperiodic_fit(f: np.ndarray, P: np.ndarray, *, fit_range: tuple[float, float] = (2.0, 30.0),
                  exclude: tuple[float, float] = (7.0, 14.0)) -> tuple[np.ndarray, np.ndarray]:
    """Aperiodic exponent and offset per channel from a robust line in log-log space.

    Models the spectrum as ``P(f) = 10**offset * f**(-exponent)`` and fits it
    with the Theil-Sen estimator (median of pairwise slopes) over
    ``fit_range``, with the alpha region dropped. The median makes it robust
    to the remaining narrow peaks (beta, residual line noise), which an
    ordinary least-squares fit would chase.

    Limits worth stating:

    * no "knee": below a few Hz real spectra often flatten, so a fit range
      starting at 1 Hz underestimates the exponent; start at 2 Hz or above;
    * filter edges bend the spectrum, so keep the range well inside the
      band-pass: a zero-phase 1-45 Hz filter already removes about 40% of
      the power at 40 Hz, hence the default 2-30 Hz;
    * broad peaks wider than the exclusion zone still bias the slope;
      for a full periodic/aperiodic decomposition use a dedicated
      spectral-parameterisation model.
    """
    m = (f >= fit_range[0]) & (f <= fit_range[1]) & ~((f >= exclude[0]) & (f <= exclude[1]))
    lf = np.log10(f[m])
    lp = np.log10(np.maximum(P[m], 1e-30))
    exp_, off = np.full(P.shape[1], np.nan), np.full(P.shape[1], np.nan)
    for c in range(P.shape[1]):
        if np.all(np.isfinite(lp[:, c])):
            slope, intercept, *_ = stats.theilslopes(lp[:, c], lf)
            exp_[c], off[c] = -slope, intercept
    return exp_, off


def peak_alpha(f: np.ndarray, P: np.ndarray, exponent: np.ndarray, offset: np.ndarray, *,
               search: tuple[float, float] = (7.0, 13.0), min_peak_log10: float = 0.1) -> np.ndarray:
    """Peak alpha frequency per channel: centre of gravity of power above the aperiodic fit.

    The aperiodic component is subtracted first; otherwise the 1/f slope pulls
    the centre of gravity towards the low edge of the search range, and a
    person with a steeper spectrum appears to have slower alpha. The centre of
    gravity rather than the arg-max, because the arg-max jumps between adjacent
    bins when two are nearly equal. A channel whose residual, smoothed over
    2 Hz so that a single noisy bin cannot qualify, never rises
    ``min_peak_log10`` above the fit has no alpha peak and gets NaN -- not the
    middle of the search range.
    """
    m = (f >= search[0]) & (f <= search[1])
    fit = 10 ** (offset[None, :] - exponent[None, :] * np.log10(f[m])[:, None])
    resid = P[m] - fit
    log_excess = np.log10(np.maximum(P[m], 1e-30)) - np.log10(fit)
    w = np.clip(resid, 0, None)
    paf = (f[m][:, None] * w).sum(axis=0) / np.maximum(w.sum(axis=0), 1e-30)
    width = max(1, int(round(2.0 / (f[1] - f[0]))))
    smooth = ndimage.uniform_filter1d(log_excess, width, axis=0, mode="nearest")
    return np.where(smooth.max(axis=0) >= min_peak_log10, paf, np.nan)


@dataclass
class SpectralFeatures:
    """One session's spectral features.

    Attributes
    ----------
    freqs, psd : the clean-epoch spectrum, (n_freq,) and (n_freq, n_channels)
    power : DataFrame, one row per channel x band: ``absolute`` (uV^2) and
        ``relative`` (share of the summed power over all bands analysed)
    channels : DataFrame, one row per channel: ``paf``, ``aperiodic_exponent``,
        ``aperiodic_offset``, ``good``
    asymmetry : DataFrame, one row per homologous pair: ``left``, ``right``,
        ``region``, ``value`` = ln(right alpha) - ln(left alpha)
    n_epochs, clean_seconds : how much data the estimates rest on
    """
    subject: str
    session: str
    task: str
    freqs: np.ndarray
    psd: np.ndarray
    power: pd.DataFrame
    channels: pd.DataFrame
    asymmetry: pd.DataFrame
    n_epochs: int
    clean_seconds: float
    meta: dict = field(default_factory=dict)

    def to_long(self, *, per_channel: bool = True) -> pd.DataFrame:
        """Tidy feature rows for :meth:`precisionwear.Study.add_features`.

        Measures: ``{band}_abs`` / ``{band}_rel`` (mean over good channels) and,
        with ``per_channel``, ``{band}_abs_{channel}`` etc.; ``paf``,
        ``aperiodic_exponent`` (means) and their per-channel versions;
        ``alpha_asym_{L}_{R}`` per pair; ``faa`` (mean over frontal pairs, only
        when the montage has any); ``alpha_asym_ear`` (mean over ear pairs) --
        named differently on purpose, because a left/right difference at the
        ears is a temporal asymmetry and is not comparable with frontal alpha
        asymmetry; ``fraction_clean`` and ``clean_seconds``.
        """
        good = self.channels.set_index("channel")["good"]
        pw = self.power[self.power.channel.map(good)]
        rows: list[tuple[str, float]] = []
        for kind, short in (("absolute", "abs"), ("relative", "rel")):
            for b, g in pw.groupby("band", sort=False):
                rows.append((f"{b}_{short}", g[kind].mean()))
                if per_channel:
                    rows += [(f"{b}_{short}_{c}", v) for c, v in zip(g.channel, g[kind])]
        ch = self.channels[self.channels.good]
        for col in ("paf", "aperiodic_exponent"):
            rows.append((col, ch[col].mean()))
            if per_channel:
                rows += [(f"{col}_{c}", v) for c, v in zip(ch.channel, ch[col])]
        a = self.asymmetry
        rows += [(f"alpha_asym_{l}_{r}", v) for l, r, v in zip(a.left, a.right, a.value)]
        for region, name in (("frontal", "faa"), ("ear", "alpha_asym_ear")):
            sel = a[a.region == region]
            if len(sel):
                rows.append((name, sel.value.mean()))
        rows += [("fraction_clean", self.meta.get("fraction_kept", np.nan)), ("clean_seconds", self.clean_seconds)]
        out = pd.DataFrame(rows, columns=["measure", "value"])
        return out.assign(subject=self.subject, session=self.session, task=self.task, modality="eeg")[
            ["subject", "session", "task", "modality", "measure", "value"]]


def spectral_features(rec: EEGRecording, *, bands: Mapping[str, tuple[float, float]] = BANDS,
                      epoch: float = 4.0, overlap: float = 0.5, min_epochs: int = 5,
                      paf_range: tuple[float, float] = (7.0, 13.0),
                      aperiodic_range: tuple[float, float] = (2.0, 30.0)) -> SpectralFeatures:
    """Band power, peak alpha frequency, alpha asymmetry and aperiodic exponent for one session.

    Parameters
    ----------
    rec : EEGRecording
        Preferably preprocessed: only unflagged epochs and good channels
        contribute (bad channels get NaN).
    epoch : float
        Seconds per periodogram; 4 s gives 0.25 Hz resolution, fine enough
        for peak alpha frequency.
    min_epochs : int
        Fewer clean epochs raise :class:`InsufficientDataError`.

    Notes
    -----
    Relative power divides out overall amplitude, which is where much
    session-to-session nuisance variance (impedance, placement, skin) lives;
    absolute power keeps it. Both are returned because they do not rank people
    identically. Raw band power is strongly right-skewed: take logs before any
    analysis that assumes normality.

    Asymmetry is ln(right) - ln(left) absolute alpha power. Alpha is inversely
    related to cortical activity, so a positive value means relatively more
    left-hemisphere activity.
    """
    f, P, n_ep = clean_psd(rec, epoch=epoch, overlap=overlap, min_epochs=min_epochs)
    P = np.where(rec.good[None, :], P, np.nan)
    absolute = np.column_stack([band_power(f, P, r) for r in bands.values()])        # (C, B)
    relative = absolute / absolute.sum(axis=1, keepdims=True)
    names = list(bands)
    power = pd.DataFrame({"channel": np.repeat(rec.channels, len(names)), "band": names * rec.n_channels,
                          "absolute": absolute.ravel(), "relative": relative.ravel()})
    expo, off = aperiodic_fit(f, P, fit_range=aperiodic_range)
    paf = peak_alpha(f, P, expo, off, search=paf_range)
    channels = pd.DataFrame({"channel": rec.channels, "paf": paf, "aperiodic_exponent": expo,
                             "aperiodic_offset": off, "good": rec.good})
    alpha = band_power(f, P, bands.get("alpha", (8.0, 13.0)))
    return SpectralFeatures(rec.subject, rec.session, rec.task, f, P, power, channels,
                            _asymmetry(rec, alpha), n_ep, float(rec.clean.sum() / rec.fs),
                            meta={"fraction_kept": rec.meta.get("fraction_kept", float(rec.clean.mean()))})


def _asymmetry(rec: EEGRecording, alpha: np.ndarray) -> pd.DataFrame:
    cols = ["left", "right", "region", "value"]
    m = rec.montage
    if m is None:
        return pd.DataFrame(columns=cols)
    region = dict(zip(m.labels, m.region))
    rows = []
    for l, r in m.pairs:
        il, ir = rec.channels.index(l), rec.channels.index(r)
        reg = region[l] if region[l] == region[r] else "mixed"
        rows.append((l, r, reg, np.log(alpha[ir]) - np.log(alpha[il])))
    return pd.DataFrame(rows, columns=cols)
