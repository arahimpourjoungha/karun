"""Synthetic EEG with known sources, known coupling and known head geometry.

The generative model is the one that makes volume conduction a problem:

    sensors(t) = L @ sources(t) + noise(t)

with no delay in ``L``: every source reaches every electrode instantaneously,
weighted by distance. Each source is aperiodic (1/f) activity plus a
narrow-band alpha oscillator; coupling between sources is planted as a
*lagged* copy. A person's head is their leadfield ``L``; a session is a fresh
draw of source activity, optionally with slight electrode jitter.

Because the truth is known, the generator answers questions no real dataset
can: whether a connectivity measure reports coupling that is not there, and
whether "individual" connectomes are individual brains or individual heads.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy import signal

from .montages import Montage
from .recording import EEGRecording


def pink_noise(n: int, exponent: float, rng: np.random.Generator, n_signals: int = 1) -> np.ndarray:
    """Unit-variance noise with power spectrum proportional to ``f**-exponent``, shape (n, n_signals)."""
    k = np.fft.rfftfreq(n)
    k[0] = k[1]
    spec = (rng.standard_normal((k.size, n_signals)) + 1j * rng.standard_normal((k.size, n_signals)))
    x = np.fft.irfft(spec * k[:, None] ** (-exponent / 2), n=n, axis=0)
    return (x - x.mean(axis=0)) / x.std(axis=0)


def oscillation(n: int, fs: float, freq: float, rng: np.random.Generator, n_signals: int = 1,
                bandwidth: float = 2.0) -> np.ndarray:
    """Unit-variance narrow-band stochastic oscillation around ``freq`` Hz, shape (n, n_signals).

    Filtered white noise rather than a sinusoid, so amplitude and phase wander
    as real alpha does and epochs are not trivially phase-locked.
    """
    sos = signal.butter(2, [(freq - bandwidth / 2) / (fs / 2), (freq + bandwidth / 2) / (fs / 2)],
                        btype="bandpass", output="sos")
    x = signal.sosfiltfilt(sos, rng.standard_normal((n, n_signals)), axis=0)
    return x / x.std(axis=0)


def distance_leadfield(electrodes: np.ndarray, sources: np.ndarray, spread: float = 0.6) -> np.ndarray:
    """Instantaneous mixing (n_electrodes, n_sources): a Gaussian fall-off with distance.

    Not a physical forward model, but it has the property that matters here:
    neighbouring electrodes see the same sources with similar weights, so their
    signals share zero-lag variance. ``spread`` (in head radii) plays the role
    of skull and scalp blurring; larger means more volume conduction.
    """
    d2 = ((electrodes[:, None, :] - sources[None, :, :]) ** 2).sum(axis=-1)
    return np.exp(-d2 / (2 * spread ** 2))


@dataclass(frozen=True)
class Head:
    """A synthetic person's head: source locations, blurring and resulting leadfield."""
    sources: np.ndarray
    spread: float
    leadfield: np.ndarray


def random_head(montage: Montage, template_sources: np.ndarray, rng: np.random.Generator, *,
                spread: float = 0.6, geometry_sd: float = 0.15, spread_sd: float = 0.1) -> Head:
    """One person's head: the template sources displaced and blurred individually.

    ``geometry_sd`` (head radii) moves each source, and ``spread_sd`` scales the
    blurring, standing in for individual anatomy (cortical folding, skull
    thickness). The source *dynamics* are not touched -- two heads from this
    function differ only in how the same kind of brain activity reaches the
    electrodes.
    """
    src = template_sources + geometry_sd * rng.standard_normal(template_sources.shape)
    src = 0.7 * src / np.linalg.norm(src, axis=1, keepdims=True)
    s = spread * float(np.exp(spread_sd * rng.standard_normal()))
    return Head(src, s, distance_leadfield(montage.positions, src, s))


def template_sources(n: int, rng: np.random.Generator) -> np.ndarray:
    """``n`` source locations spread over the upper hemisphere at 0.7 head radii."""
    v = rng.standard_normal((n, 3))
    v[:, 2] = np.abs(v[:, 2]) + 0.3
    return 0.7 * v / np.linalg.norm(v, axis=1, keepdims=True)


def simulate_sources(n: int, fs: float, n_sources: int, rng: np.random.Generator, *,
                     aperiodic_exponent: float = 1.5, alpha_freq: float | Sequence[float] = 10.0,
                     alpha_amplitude: float = 1.5, coupling: Sequence[tuple[int, int, float, float]] = ()
                     ) -> np.ndarray:
    """Source activity (n, n_sources) in arbitrary units.

    ``coupling`` entries ``(sender, receiver, lag_seconds, strength)`` add a
    delayed, scaled copy of the sender's alpha oscillation to the receiver --
    a genuine, *lagged* interaction, which is what a volume-conduction-robust
    measure should detect.
    """
    freqs = np.broadcast_to(np.asarray(alpha_freq, float), (n_sources,))
    alpha = np.column_stack([oscillation(n, fs, f, rng)[:, 0] for f in freqs])
    out = pink_noise(n, aperiodic_exponent, rng, n_sources) + alpha_amplitude * alpha
    for i, j, lag, strength in coupling:
        out[:, j] += strength * alpha_amplitude * np.roll(alpha[:, i], int(round(lag * fs)))
    return out


def simulate_recording(leadfield: np.ndarray, sources: np.ndarray, fs: float, rng: np.random.Generator, *,
                       montage: Montage | None = None, channels: Sequence[str] | None = None,
                       scale_uv: float = 10.0, noise_uv: float = 2.0, subject: str = "", session: str = "",
                       task: str = "rest") -> EEGRecording:
    """Project ``sources`` through ``leadfield`` and add independent sensor noise."""
    X = scale_uv * sources @ leadfield.T + noise_uv * rng.standard_normal((sources.shape[0], leadfield.shape[0]))
    labels = list(montage.labels) if montage is not None else \
        list(channels) if channels is not None else [f"Ch{k + 1}" for k in range(leadfield.shape[0])]
    return EEGRecording(X, fs, labels, montage=montage, subject=subject, session=session, task=task,
                        meta={"synthetic": True})
