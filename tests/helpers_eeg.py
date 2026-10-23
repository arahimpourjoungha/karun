"""Synthetic EEG cohorts for the EEG tests."""
from __future__ import annotations

import numpy as np

from precisionwear.eeg import EEGRecording, get_montage
from precisionwear.eeg.synthetic import (pink_noise, random_head, simulate_recording, simulate_sources,
                                         template_sources)

CAP12 = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "T7", "T8"]


def single_channel(fs: float = 250.0, duration: float = 120.0, *, exponent: float = 1.5, alpha_hz: float | None = 10.0,
                   alpha_amp: float = 1.5, rng: int = 0) -> EEGRecording:
    """One channel of 1/f activity, optionally with an alpha oscillator, in microvolts."""
    from precisionwear.eeg.synthetic import oscillation
    g = np.random.default_rng(rng)
    n = int(fs * duration)
    x = pink_noise(n, exponent, g)[:, 0]
    if alpha_hz is not None:
        x = x + alpha_amp * oscillation(n, fs, alpha_hz, g)[:, 0]
    return EEGRecording(10 * x[:, None], fs, ["Oz"], subject="s", session="1")


def cohort(*, n_subjects: int = 8, n_sessions: int = 4, duration: float = 60.0, fs: float = 128.0,
           n_sources: int = 6, same_head: bool = False, coupling_per_subject: bool = False,
           montage: str = "10-20", channels: list[str] | None = CAP12, rng: int = 0) -> list[EEGRecording]:
    """Subjects whose brains are statistically identical unless asked otherwise.

    Default: independent sources (no true connectivity at all), every subject
    with their own head (leadfield). Any identification above chance is then
    produced by geometry alone.

    ``same_head=True, coupling_per_subject=True`` is the positive control:
    one shared leadfield, but each subject has their own lagged source
    coupling, stable across their sessions.
    """
    g = np.random.default_rng(rng)
    m = get_montage(montage)
    m = m.subset(channels) if channels else m
    tmpl = template_sources(n_sources, g)
    shared = random_head(m, tmpl, g)
    recs = []
    for s in range(n_subjects):
        head = shared if same_head else random_head(m, tmpl, g)
        couple = []
        if coupling_per_subject:
            pairs = g.choice(n_sources, size=(2, 2), replace=False)
            couple = [(int(a), int(b), 0.025, 1.5) for a, b in pairs]
        for k in range(n_sessions):
            src = simulate_sources(int(duration * fs), fs, n_sources, g, alpha_freq=g.uniform(9, 11, n_sources),
                                   coupling=couple)
            recs.append(simulate_recording(head.leadfield, src, fs, g, montage=m, subject=f"S{s:02d}",
                                           session=str(k + 1)))
    return recs
