r"""Channel-level resting-state fNIRS with scalp physiology, motion and planted connectivity.

One recording is generated as haemoglobin concentration changes on a
headband layout (default the full wNIRS montage, 31 long and 6 short
channels) and returned as a :class:`wnirs.types.Hb` together with the truth
it was built from (:class:`RestTruth`).

The generative model
--------------------
For long channel ``c`` and short channel ``s`` at sample ``t``::

    long_c(t)  = scale * [ brain_c(t) + a * w_c g(t) + m_c(t) + sigma_e e_c(t) ]
    short_s(t) = scale * [               a * u_s g(t) + m_s(t) + sigma_s e_s(t) ]

**Brain** ``brain_c`` is AR(p) noise: an AR filter (by default a different
stable AR(5) per channel) applied to white innovations, scaled to unit
variance. Connections are planted in the innovations before filtering
(Lanka, Bortfeld & Huppert 2022): each pair in ``zero_lag`` shares a white
source at lag 0, and each ``(target, source, lag)`` in ``lagged`` gives the
target the source's private innovation ``lag`` samples late, so the edge is
directed source -> target. ``coupling`` is the SD of the shared innovation
relative to the unit private one.

**Systemic physiology** ``g`` is one unit-variance signal, the sum of four
rhythms that reach the head through the scalp circulation: a slow drift
(AR(1), below ~0.05 Hz), Mayer waves (an AR(2) resonance near 0.1 Hz),
respiration (near 0.25 Hz) and the cardiac pulse (near 1.1 Hz; left out
when it is above 90% of the Nyquist frequency). Each rhythm's centre
frequency is drawn per recording, and their variance shares are
``PHYSIOLOGY_SHARES``. Both long and short channels see ``g``, each through
its own positive spatial weight (``w``, ``u``) -- the coupling of that
channel's light path to the scalp vasculature -- and the session amplitude
``a``.

**The physiological fingerprint.** The spatial weights belong to a person:
they come from :func:`physiology_weights` (a smooth gradient over the
headband plus channel-specific scatter, log-normal around 1) and are passed
in unchanged for every session of that person, as a stable scalp and
vascular geometry would be. What varies session to session is the
amplitude ``a = systemic * exp(N(0, amplitude_sd^2))`` (arousal, posture,
time of day) and of course the realisation of ``g``. Because Pearson
correlation of long channels carries ``w_i w_j a^2`` from the shared
physiology, its matrix is person-specific even when the brains are
identical; partialling out the short channels removes it.

**Motion** ``m``: ``motion`` spikes (a one-second Hanning bump at one time on
every channel, with a channel-specific random amplitude and sign) and
``shifts`` baseline shifts (a step at one time on a random third of the
channels, persisting to the end).

``scale`` converts the unit-variance brain signal to micromolar. HbR is
``-0.4`` times the HbO signal plus a little independent noise.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import signal
from wnirs.io import load_layout
from wnirs.types import Conditions, Hb

PHYSIOLOGY_SHARES = {"drift": 0.35, "mayer": 0.35, "respiration": 0.18, "cardiac": 0.12}
"""Variance share of each rhythm in the systemic signal ``g`` (renormalised when cardiac is dropped)."""

PHYSIOLOGY_HZ = {"drift": 0.02, "mayer": 0.1, "respiration": 0.25, "cardiac": 1.1}
"""Centre frequency of each rhythm (for the drift, the corner of its AR(1) spectrum)."""


@dataclass
class RestTruth:
    """What one resting-state recording was generated from.

    Channel indices in ``zero_lag`` and ``lagged`` count the *long* channels
    in layout order (the order of the rows and columns of
    :func:`wnirs.analysis.connectivity` with ``method='partial'``).

    Attributes
    ----------
    zero_lag : list of (i, j)
        Undirected zero-lag edges, ``i < j``.
    lagged : list of (target, source, lag)
        Directed edges source -> target, ``lag`` in samples.
    coupling : float
        SD of each shared innovation relative to the private one.
    w_long, w_short : arrays
        Spatial weights of the systemic signal on the long and short channels.
    amplitude : float
        Session amplitude ``a`` of the systemic signal.
    systemic : (T,) array
        The unit-variance systemic signal ``g``.
    rhythms : dict
        Centre frequency (Hz) of each rhythm used in this recording.
    ar : (L, p) array
        AR coefficients of every long channel's brain noise.
    motion : DataFrame
        One row per artefact: ``kind`` ('spike' or 'shift') and ``onset`` (s).
    """
    zero_lag: list
    lagged: list
    coupling: float
    w_long: np.ndarray
    w_short: np.ndarray
    amplitude: float
    systemic: np.ndarray
    rhythms: dict
    ar: np.ndarray
    motion: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=["kind", "onset"]))

    def adjacency(self, n_long: int, *, directed: bool = False) -> np.ndarray:
        """Boolean (L, L) matrix of the planted edges.

        Undirected (default): zero-lag and lagged edges, symmetric. Directed:
        lagged edges only, indexed ``[target, source]`` like
        :class:`wnirs.analysis.connectivity_methods.Granger`.
        """
        A = np.zeros((n_long, n_long), bool)
        if directed:
            for t, s, _ in self.lagged:
                A[t, s] = True
            return A
        for i, j in self.zero_lag:
            A[i, j] = A[j, i] = True
        for t, s, _ in self.lagged:
            A[t, s] = A[s, t] = True
        return A


def rest_layout(layout: str | pd.DataFrame = "full", n_long: int | None = None, n_short: int | None = None
                ) -> pd.DataFrame:
    """The channel layout of a recording.

    ``layout`` is a wnirs built-in name or table (see
    :func:`wnirs.io.load_layout`). Alternatively ``n_long`` and ``n_short``
    build a minimal generic layout (long channels first, then shorts), useful
    for small, fast simulations.
    """
    if n_long is not None:
        n_short = n_short or 0
        k = np.arange(n_long + n_short)
        return pd.DataFrame({"S": k // 4 + 1, "D": k + 1, "C": k + 1, "Row": k // 6 + 1, "Column": k % 6 + 1,
                             "Type": np.where(k >= n_long, 2, 1), "Index": k + 1,
                             "Label": [f"S{k_ // 4 + 1}-D{k_ + 1}" + (" (sc)" if k_ >= n_long else "")
                                       for k_ in k]})
    if isinstance(layout, pd.DataFrame):
        return layout.reset_index(drop=True)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")      # display-slot notices are irrelevant to simulation
        return load_layout(layout).reset_index(drop=True)


def physiology_weights(layout: pd.DataFrame, rng: np.random.Generator | int | None = None, *,
                       spread: float = 0.45, smooth: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """A person's spatial weights of the systemic signal on long and short channels.

    ``log w = spread * (sqrt(smooth) * gradient + sqrt(1 - smooth) * scatter)``,
    where ``gradient`` is a random linear trend over the headband's
    ``Row``/``Column`` grid (standardised) and ``scatter`` independent
    N(0, 1) per channel. Weights are therefore positive, around 1, vary by
    ``spread`` on the log scale, and are spatially smooth to degree
    ``smooth``. Draw once per person and reuse for all their sessions.

    Returns
    -------
    w_long, w_short : arrays in layout order of the long and the short channels
    """
    rng = np.random.default_rng(rng)
    pos = layout[["Row", "Column"]].to_numpy(float)
    pos = (pos - pos.mean(0)) / np.where(pos.std(0) > 0, pos.std(0), 1.0)
    grad = pos @ rng.standard_normal(2)
    grad = (grad - grad.mean()) / (grad.std() if grad.std() > 0 else 1.0)
    z = np.sqrt(smooth) * grad + np.sqrt(1 - smooth) * rng.standard_normal(len(layout))
    w = np.exp(spread * z)
    kind = layout["Type"].to_numpy()
    return w[kind == 1], w[kind == 2]


def random_edges(n_long: int, n_edges: int, rng: np.random.Generator | int | None = None, *,
                 exclude: Sequence[tuple[int, int]] = ()) -> list[tuple[int, int]]:
    """``n_edges`` distinct random undirected pairs ``(i, j)``, ``i < j``, avoiding ``exclude``."""
    rng = np.random.default_rng(rng)
    taken = {tuple(sorted(e[:2])) for e in exclude}
    pairs = [(i, j) for i in range(n_long) for j in range(i + 1, n_long) if (i, j) not in taken]
    pick = rng.choice(len(pairs), size=n_edges, replace=False)
    return [pairs[k] for k in sorted(pick)]


def _resonance(rng: np.random.Generator, T: int, f: float, fs: float, bandwidth: float, burn: int = 500
               ) -> np.ndarray:
    """Unit-variance AR(2) resonance at ``f`` Hz with roughly ``bandwidth`` Hz width."""
    r = np.exp(-np.pi * bandwidth / fs)
    x = signal.lfilter([1.0], [1.0, -2 * r * np.cos(2 * np.pi * f / fs), r * r],
                       rng.standard_normal(T + burn))[burn:]
    return x / x.std()


def systemic_signal(T: int, fs: float, rng: np.random.Generator | int | None = None,
                    shares: dict | None = None) -> tuple[np.ndarray, dict]:
    """The unit-variance systemic signal ``g`` and the centre frequency of each rhythm.

    Slow drift (AR(1)), Mayer waves (0.08-0.12 Hz), respiration
    (0.2-0.3 Hz) and the cardiac pulse (0.9-1.3 Hz) mixed with variance
    ``shares`` (default :data:`PHYSIOLOGY_SHARES`); the cardiac term is
    dropped when it would be within 10% of the Nyquist frequency.
    """
    rng = np.random.default_rng(rng)
    shares = dict(PHYSIOLOGY_SHARES if shares is None else shares)
    hz = {"drift": PHYSIOLOGY_HZ["drift"], "mayer": rng.uniform(0.08, 0.12),
          "respiration": rng.uniform(0.2, 0.3), "cardiac": rng.uniform(0.9, 1.3)}
    if hz["cardiac"] > 0.45 * fs:
        shares.pop("cardiac", None)
    parts = {}
    if shares.get("drift"):
        rho = np.exp(-2 * np.pi * hz["drift"] / fs)
        x = signal.lfilter([1.0], [1.0, -rho], rng.standard_normal(T + 2000))[2000:]
        parts["drift"] = x / x.std()
    bw = {"mayer": 0.03, "respiration": 0.04, "cardiac": 0.08}
    for k in ("mayer", "respiration", "cardiac"):
        if shares.get(k):
            parts[k] = _resonance(rng, T, hz[k], fs, bw[k])
    total = sum(shares[k] for k in parts)
    g = sum(np.sqrt(shares[k] / total) * parts[k] for k in parts)
    g = g / g.std()
    return g, {k: hz[k] for k in parts}


def _stable_ar(rng: np.random.Generator, order: int, persistence: float) -> np.ndarray:
    """Coefficients of a stable AR(order) with positive, decaying weights summing to ``persistence``."""
    phi = np.cumsum(rng.uniform(size=order))[::-1]
    return persistence * phi / phi.sum()


def resting_state(*, layout: str | pd.DataFrame = "full", n_long: int | None = None, n_short: int | None = None,
                  fs: float = 4.0, duration: float = 300.0, rng: np.random.Generator | int | None = None,
                  zero_lag: Sequence[tuple[int, int]] = (), lagged: Sequence[tuple[int, int, int]] = (),
                  coupling: float = 0.6, systemic: float = 1.5, amplitude_sd: float = 0.2,
                  weights: tuple[np.ndarray, np.ndarray] | None = None, weight_spread: float = 0.45,
                  ar_order: int = 5, ar_persistence: float = 0.9, same_ar: bool = False,
                  measurement_noise: float = 0.1, short_noise: float = 0.05, motion: int = 0, shifts: int = 0,
                  motion_amplitude: float = 15.0, scale: float = 0.1, subject: str = "sim", session: str = "1",
                  task: str = "Rest") -> tuple[Hb, RestTruth]:
    """Simulate one resting-state recording; see the module docstring for the model.

    Parameters
    ----------
    layout : str or DataFrame
        wnirs layout name or table (default the full montage); ignored when
        ``n_long`` is given (see :func:`rest_layout`).
    n_long, n_short : int, optional
        Build a minimal generic layout instead.
    fs, duration : float
        Sampling rate (Hz) and length (s).
    rng : Generator or seed
    zero_lag : sequence of (i, j)
        Zero-lag edges between long channels (long-channel indices).
    lagged : sequence of (target, source, lag)
        Directed lagged edges source -> target, lag in samples (>= 1).
    coupling : float
        SD of each shared innovation, relative to the unit private one.
    systemic : float
        Typical amplitude of the systemic signal relative to the brain signal
        (0 switches physiology off).
    amplitude_sd : float
        Session-to-session SD of the log amplitude.
    weights : (w_long, w_short), optional
        The person's spatial weights (:func:`physiology_weights`); drawn
        fresh when omitted.
    weight_spread : float
        ``spread`` of freshly drawn weights.
    ar_order, ar_persistence : int, float
        Brain noise AR order and the sum of its coefficients.
    same_ar : bool
        One AR filter for every channel instead of one per channel.
    measurement_noise, short_noise : float
        SD of white measurement noise on long and short channels.
    motion, shifts : int
        Number of motion spikes and baseline shifts.
    motion_amplitude : float
        Typical size of a motion artefact (in brain-signal SD units).
    scale : float
        Micromolar per unit of brain signal.
    subject, session, task : str
        Labels carried by the returned :class:`~wnirs.types.Hb`.

    Returns
    -------
    hb : wnirs.types.Hb
    truth : RestTruth
    """
    rng = np.random.default_rng(rng)
    lay = rest_layout(layout, n_long, n_short)
    kind = lay["Type"].to_numpy()
    L, S = int((kind == 1).sum()), int((kind == 2).sum())
    T = int(round(duration * fs))
    time = np.arange(T) / fs
    zero_lag = [tuple(sorted((int(i), int(j)))) for i, j in zero_lag]
    lagged = [(int(t), int(s), int(lag)) for t, s, lag in lagged]
    for e in zero_lag + [x[:2] for x in lagged]:
        if not all(0 <= c < L for c in e) or e[0] == e[1]:
            raise ValueError(f"Edge {e} is not a pair of distinct long channels 0..{L - 1}.")
    if any(lag < 1 for *_, lag in lagged):
        raise ValueError("Lagged edges need a lag of at least one sample.")

    # brain: AR(p) noise with connections planted in the innovations
    burn = 50 * ar_order
    e = rng.standard_normal((T + burn, L))
    for i, j in zero_lag:
        s = coupling * rng.standard_normal(T + burn)
        e[:, i] += s
        e[:, j] += s
    for t, s_, lag in lagged:
        x = coupling * rng.standard_normal(T + burn + lag)
        e[:, s_] += x[lag:]
        e[:, t] += x[:T + burn]
    if same_ar:
        ar = np.tile(_stable_ar(rng, ar_order, ar_persistence), (L, 1))
    else:
        ar = np.vstack([_stable_ar(rng, ar_order, ar_persistence) for _ in range(L)])
    brain = np.column_stack([signal.lfilter([1.0], np.r_[1.0, -ar[c]], e[:, c]) for c in range(L)])[burn:]
    brain /= brain.std(axis=0)

    # systemic physiology through the person's spatial weights
    w_long, w_short = physiology_weights(lay, rng, spread=weight_spread) if weights is None else weights
    w_long, w_short = np.asarray(w_long, float), np.asarray(w_short, float)
    if w_long.size != L or w_short.size != S:
        raise ValueError(f"weights have {w_long.size} long and {w_short.size} short entries; the layout has "
                         f"{L} and {S}.")
    g, rhythms = systemic_signal(T, fs, rng)
    amp = float(systemic * np.exp(amplitude_sd * rng.standard_normal())) if systemic > 0 else 0.0

    X = np.empty((T, L + S))
    long_cols, short_cols = np.flatnonzero(kind == 1), np.flatnonzero(kind == 2)
    X[:, long_cols] = brain + amp * w_long * g[:, None] + measurement_noise * rng.standard_normal((T, L))
    X[:, short_cols] = amp * w_short * g[:, None] + short_noise * rng.standard_normal((T, S))

    # motion
    events = []
    margin = int(5 * fs)
    width = max(int(round(fs)), 2)
    for t0 in rng.choice(np.arange(margin, T - margin), motion, replace=False) if motion else []:
        X[t0:t0 + width] += motion_amplitude * np.hanning(width)[:, None] * rng.normal(0.0, 1.0, L + S)
        events.append(("spike", t0 / fs))
    for t0 in rng.choice(np.arange(margin, T - margin), shifts, replace=False) if shifts else []:
        hit = rng.random(L + S) < 1 / 3
        X[t0:, hit] += 0.3 * motion_amplitude * rng.normal(0.0, 1.0, hit.sum())
        events.append(("shift", t0 / fs))

    hbo = scale * X
    hbr = -0.4 * hbo + 0.2 * scale * measurement_noise * rng.standard_normal(X.shape)
    hb = Hb(subject=str(subject), task=task, session=str(session), time=time, fs=float(fs), hbo=hbo, hbr=hbr,
            layout=lay, conditions=Conditions(), channel_status=np.full(L + S, "ok", dtype=object),
            steps=["simulated resting state"], meta={"simulated": True})
    truth = RestTruth(zero_lag=zero_lag, lagged=lagged, coupling=float(coupling), w_long=w_long, w_short=w_short,
                      amplitude=amp, systemic=g, rhythms=rhythms, ar=ar,
                      motion=pd.DataFrame(events, columns=["kind", "onset"]).sort_values("onset",
                                                                                          ignore_index=True))
    return hb, truth


def rest_cohort(n_subjects: int, n_sessions: int, *, differ: str = "physiology", n_edges: int = 8,
                shared_edges: Sequence[tuple[int, int]] = (), rng: np.random.Generator | int | None = None,
                weight_spread: float = 0.45, **kw) -> tuple[list[Hb], pd.DataFrame]:
    """People x sessions of resting state where people differ only in what ``differ`` says.

    ``differ='physiology'``: every person has their own spatial weights of
    the systemic signal (:func:`physiology_weights`), the same in all their
    sessions; the brain network (``shared_edges``, possibly none) is
    identical in everyone. ``differ='brain'``: one set of spatial weights for
    everyone, but each person has ``n_edges`` zero-lag edges of their own
    (on top of ``shared_edges``), stable across their sessions.
    ``differ='both'`` combines the two. Remaining keywords go to
    :func:`resting_state`; the session amplitude and every signal
    realisation are drawn fresh per session.

    Returns
    -------
    recordings : list of Hb
        Subject-major order, labelled ``P01``... and sessions ``1``...
    truth : DataFrame
        One row per recording: subject, session, amplitude, edges (the
        zero-lag edges planted), and the RestTruth object.
    """
    if differ not in ("physiology", "brain", "both"):
        raise ValueError("differ must be 'physiology', 'brain' or 'both'.")
    rng = np.random.default_rng(rng)
    lay = rest_layout(kw.pop("layout", "full"), kw.pop("n_long", None), kw.pop("n_short", None))
    L = int((lay["Type"] == 1).sum())
    common = physiology_weights(lay, rng, spread=weight_spread)
    recs, rows = [], []
    for p in range(n_subjects):
        subject = f"P{p + 1:02d}"
        weights = physiology_weights(lay, rng, spread=weight_spread) if differ != "brain" else common
        edges = list(shared_edges)
        if differ != "physiology":
            edges += random_edges(L, n_edges, rng, exclude=shared_edges)
        for s in range(n_sessions):
            hb, truth = resting_state(layout=lay, rng=rng, zero_lag=edges, weights=weights, subject=subject,
                                      session=str(s + 1), **kw)
            recs.append(hb)
            rows.append({"subject": subject, "session": str(s + 1), "amplitude": truth.amplitude,
                         "edges": truth.zero_lag, "truth": truth})
    return recs, pd.DataFrame(rows)


__all__ = ["PHYSIOLOGY_HZ", "PHYSIOLOGY_SHARES", "RestTruth", "physiology_weights", "random_edges", "rest_cohort",
           "rest_layout", "resting_state", "systemic_signal"]
