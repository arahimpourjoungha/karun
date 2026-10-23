"""Electrode layouts: which channel is which electrode, on which side, roughly where.

Everything downstream needs some of this. Band power is reported per
electrode, alpha asymmetry needs homologous left/right pairs, a linked
reference needs to know which electrodes are the ears or mastoids, and a
synthetic leadfield needs positions.

Positions are approximate points on a unit sphere (x to the right, y to the
nose, z to the vertex). They are good enough to build distance-based
leadfields and to draw a schematic topography; they are not digitised
coordinates and must not be used for source localisation.

Two wearable layouts are included because their geometry changes what the
data can support:

* **around-ear** electrodes sit centimetres apart over the same temporal
  cortex. Volume conduction between them is severe, so zero-lag connectivity
  measures report geometry rather than coupling (see
  :mod:`precisionwear.eeg.connectivity`), and a left/right alpha difference is
  a *temporal* asymmetry, not frontal alpha asymmetry.
* a **frontal headband** has homologous prefrontal pairs, so frontal alpha
  asymmetry is defined, but it sits over the forehead where eye movements and
  muscle dominate; expect a large share of windows to be flagged.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ..errors import PrecisionwearWarning


class MontageWarning(PrecisionwearWarning):
    """The channels in a file do not match the montage asked for."""


@dataclass(frozen=True)
class Montage:
    """A named electrode layout.

    Attributes
    ----------
    name : str
    labels : tuple of str
        Channel labels in recording order.
    side : tuple of {'L', 'R', 'Z'}
        Hemisphere per channel; 'Z' is the midline.
    region : tuple of str
        Coarse region per channel ('frontal', 'central', 'temporal',
        'parietal', 'occipital', 'ear').
    positions : ndarray, shape (n_channels, 3)
        Approximate unit-sphere coordinates.
    pairs : tuple of (left, right)
        Homologous pairs for asymmetry, most commonly reported first.
    linked : tuple of (tuple, tuple)
        Left and right channel groups averaged by a linked reference; empty
        when the layout has none.
    description : str
    """
    name: str
    labels: tuple[str, ...]
    side: tuple[str, ...]
    region: tuple[str, ...]
    positions: np.ndarray
    pairs: tuple[tuple[str, str], ...] = ()
    linked: tuple[tuple[str, ...], tuple[str, ...]] | tuple = ()
    description: str = ""

    def __post_init__(self) -> None:
        n = len(self.labels)
        if not (len(self.side) == len(self.region) == n and np.shape(self.positions) == (n, 3)):
            raise ValueError(f"montage {self.name!r}: labels, side, region and positions disagree in length")
        unknown = {c for p in self.pairs for c in p} - set(self.labels)
        if unknown:
            raise ValueError(f"montage {self.name!r}: pair channel(s) {sorted(unknown)} are not in the layout")

    @property
    def n_channels(self) -> int:
        return len(self.labels)

    def index(self, label: str) -> int:
        """Position of ``label`` (case-insensitive)."""
        low = [c.lower() for c in self.labels]
        try:
            return low.index(label.lower())
        except ValueError:
            raise KeyError(f"{label!r} is not in montage {self.name!r}") from None

    def frontal_pairs(self) -> tuple[tuple[str, str], ...]:
        """Homologous pairs where both electrodes are frontal."""
        reg = dict(zip(self.labels, self.region))
        return tuple(p for p in self.pairs if reg[p[0]] == reg[p[1]] == "frontal")

    def subset(self, labels: Sequence[str]) -> "Montage":
        """The same layout restricted to ``labels`` (in that order)."""
        idx = [self.index(c) for c in labels]
        keep = {self.labels[i] for i in idx}
        return Montage(
            name=self.name, labels=tuple(self.labels[i] for i in idx),
            side=tuple(self.side[i] for i in idx), region=tuple(self.region[i] for i in idx),
            positions=self.positions[idx],
            pairs=tuple(p for p in self.pairs if set(p) <= keep),
            linked=tuple(tuple(c for c in g if c in keep) for g in self.linked)
            if self.linked and all(any(c in keep for c in g) for g in self.linked) else (),
            description=self.description)


def _sph(polar_deg: float, azimuth_deg: float) -> np.ndarray:
    """Unit vector from the angle off the vertex and the azimuth (0 = nose, +90 = right)."""
    t, a = np.radians(polar_deg), np.radians(azimuth_deg)
    return np.array([np.sin(t) * np.sin(a), np.sin(t) * np.cos(a), np.cos(t)])


def _mid(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    m = a + b
    return m / np.linalg.norm(m)


def _ten_twenty() -> Montage:
    # The 10-20 rules put the outer ring 72 degrees off the vertex and the
    # midline electrodes at 36-degree steps; the inner F/P electrodes are
    # approximated as the midpoint between their midline and outer neighbours.
    p: dict[str, np.ndarray] = {
        "Fp1": _sph(72, -18), "Fp2": _sph(72, 18), "F7": _sph(72, -54), "F8": _sph(72, 54),
        "T7": _sph(72, -90), "T8": _sph(72, 90), "P7": _sph(72, -126), "P8": _sph(72, 126),
        "O1": _sph(72, -162), "O2": _sph(72, 162),
        "Fz": _sph(36, 0), "Cz": _sph(0, 0), "Pz": _sph(36, 180),
        "C3": _sph(36, -90), "C4": _sph(36, 90),
        "A1": _sph(105, -90), "A2": _sph(105, 90),
    }
    p.update(F3=_mid(p["Fz"], p["F7"]), F4=_mid(p["Fz"], p["F8"]),
             P3=_mid(p["Pz"], p["P7"]), P4=_mid(p["Pz"], p["P8"]))
    order = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8",
             "P7", "P3", "Pz", "P4", "P8", "O1", "O2", "A1", "A2"]
    region = {"Fp": "frontal", "F": "frontal", "T": "temporal", "C": "central", "P": "parietal",
              "O": "occipital", "A": "ear"}
    return Montage(
        name="10-20", labels=tuple(order), side=tuple(_side_from_label(c) for c in order),
        region=tuple(region["Fp" if c.startswith("Fp") else c[0]] for c in order),
        positions=np.array([p[c] for c in order]),
        pairs=(("F3", "F4"), ("Fp1", "Fp2"), ("F7", "F8"), ("C3", "C4"), ("T7", "T8"),
               ("P3", "P4"), ("P7", "P8"), ("O1", "O2")),
        linked=(("A1",), ("A2",)),
        description="International 10-20 system (19 scalp electrodes plus earlobes A1/A2). "
                    "Modern names T7/T8/P7/P8 for the older T3/T4/T5/T6.")


def _around_ear() -> Montage:
    # Four electrodes per ear: canal, concha, and two behind/above the pinna.
    # They span a few centimetres, which is the point: the montage is
    # dominated by shared temporal sources.
    spots = [("1", 100, 92), ("2", 96, 100), ("3", 92, 110), ("4", 104, 112)]
    labels, side, pos = [], [], []
    for s, sign in (("L", -1), ("R", 1)):
        for tag, polar, az in spots:
            labels.append(f"{s}E{tag}")
            side.append(s)
            pos.append(_sph(polar, sign * az))
    left, right = tuple(labels[:4]), tuple(labels[4:])
    return Montage(
        name="around-ear", labels=tuple(labels), side=tuple(side), region=("ear",) * 8,
        positions=np.array(pos), pairs=tuple(zip(left, right)), linked=(left, right),
        description="Wearable in-/around-ear layout, four electrodes per ear (canal, concha, "
                    "two behind the pinna). Severe volume conduction; asymmetry here is "
                    "temporal, not frontal.")


def _headband() -> Montage:
    labels = ("AF7", "Fp1", "Fp2", "AF8")
    return Montage(
        name="headband", labels=labels, side=("L", "L", "R", "R"), region=("frontal",) * 4,
        positions=np.array([_sph(80, -40), _sph(72, -18), _sph(72, 18), _sph(80, 40)]),
        pairs=(("Fp1", "Fp2"), ("AF7", "AF8")),
        description="Four-channel frontal headband (reference at Fpz). Supports prefrontal "
                    "alpha asymmetry; ocular and muscle artefacts are frequent.")


_OLD_NAMES = {"t3": "T7", "t4": "T8", "t5": "P7", "t6": "P8"}


def _side_from_label(label: str) -> str:
    """10-20 convention: odd digits left, even right, 'z' midline."""
    tail = label.rstrip()[-1].lower()
    if tail == "z":
        return "Z"
    if tail.isdigit():
        return "L" if int(tail) % 2 else "R"
    return "Z"


MONTAGES: dict[str, Montage] = {m.name: m for m in (_ten_twenty(), _around_ear(), _headband())}


def get_montage(name: str) -> Montage:
    """A montage from :data:`MONTAGES` by name ('10-20', 'around-ear', 'headband')."""
    try:
        return MONTAGES[name]
    except KeyError:
        raise KeyError(f"unknown montage {name!r}; known: {sorted(MONTAGES)}") from None


def match_montage(labels: Sequence[str], montage: str | Montage | None = None) -> Montage | None:
    """The montage that describes ``labels``, or ``None`` when nothing fits.

    With ``montage`` given, labels are matched by name (case-insensitive, old
    T3-T6 names accepted); if the file's labels are generic (``EXG Channel 0``)
    and the counts agree, the montage's own labels are taken positionally,
    since that is what a wearable board writes. A count mismatch warns and
    returns ``None`` rather than guessing which electrodes are missing.
    Without ``montage``, labels that are all 10-20 names give that subset.
    """
    canon = [_OLD_NAMES.get(c.strip().lower(), c.strip()) for c in labels]
    if montage is None:
        ref = MONTAGES["10-20"]
        known = {c.lower() for c in ref.labels}
        return ref.subset(canon) if canon and all(c.lower() in known for c in canon) else None
    m = get_montage(montage) if isinstance(montage, str) else montage
    known = {c.lower() for c in m.labels}
    if all(c.lower() in known for c in canon):
        return m.subset(canon)
    if len(canon) == m.n_channels:
        return m
    warnings.warn(f"the file has {len(canon)} channels ({', '.join(canon[:4])}...) but montage {m.name!r} "
                  f"has {m.n_channels}; channels are left without positions or sides, so asymmetry and "
                  "linked referencing will be unavailable.", MontageWarning, stacklevel=3)
    return None
