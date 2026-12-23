"""Draw the cortical-render figure of the manuscript (paper/figures/brain_maps.pdf).

Simulated data: the simulator demo (8 people x 12 sessions, seed 7). (a) The
group t of the N-back HbO beta, from each person's mean over sessions; (b) the
strongest 4% of resting-state HbO connections, mean Fisher z over every
session; (c) the full connectivity matrix ordered by prefrontal region.
Needs ``pip install karun[brain]``; uses the fine fsaverage mesh (downloaded
once by nilearn).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from karun.simulate import demo_config, simulate_study
from karun.viz import brain, style

OUT = Path(__file__).resolve().parents[1] / "figures"


def maps():
    cfg = demo_config(n_subjects=8, n_sessions=12, seed=7)
    cfg.brain.eeg = False
    st = simulate_study(cfg).study
    beta = st.maps[("fnirs", "NBack", "hbo_beta/task")]
    X = pd.DataFrame([(m.subject, *np.asarray(m.measure, float)) for m in beta]).groupby(0).mean()
    t = (X.mean() / (X.std(ddof=1) / np.sqrt(len(X)))).to_numpy()
    rest = st.maps[("fnirs", "Rest", "hbo_z/connectivity")]
    with np.errstate(all="ignore"):
        M = np.nanmean([np.asarray(m.measure, float) for m in rest], axis=0)
    return t, M


def main() -> None:
    import matplotlib.pyplot as plt
    style.use()
    t, M = maps()
    fig = plt.figure(figsize=(style.WIDTH, 4.5))
    top, bottom = fig.subfigures(2, 1, height_ratios=[0.78, 1.2], hspace=0.0)
    brain.surface_map(t, label="group t, HbO (N-back)", threshold=1.0, mesh="fsaverage", fig=top)
    left, right = bottom.subfigures(1, 2, width_ratios=[1.75, 1], wspace=0.01)
    brain.connectivity_map(M, top=0.04, label="Fisher z", mesh="fsaverage5", fig=left)
    ax = right.add_subplot(1, 1, 1)
    brain.connectivity_matrix(M, label="Fisher z", ax=ax)
    for sub, letter, x in ((top, "a", 0.0), (left, "b", 0.0), (right, "c", 0.0)):
        sub.text(x, 0.98, letter, fontsize=9, fontweight="bold", va="top", ha="left")
    style.save(fig, "brain_maps", OUT)
    print("wrote", OUT / "brain_maps.pdf")


if __name__ == "__main__":
    main()
