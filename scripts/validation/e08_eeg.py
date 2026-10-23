"""E8. EEG volume conduction: what each connectivity measure reports, and fingerprinting from head geometry.

Design
------
(a) :func:`precisionwear.eeg.volume_conduction_check` over many seeds: each
measure on *pure instantaneous mixing* (one alpha source seen by six
electrodes, nothing coupled) and on *genuine lagged coupling* (two sources,
the second receiving the first's alpha 25 ms later). Planted truth:
connectivity is zero in the first scenario and non-zero in the second.

(b) Heads only. :func:`helpers_eeg.cohort`: 8 people x 4 sessions x 60 s,
12 channels, six independent sources with identical statistics in everyone
(no coupling anywhere); people differ only in their head (leadfield). The
artefact amplitude threshold is raised to 400 uV for these synthetic data
(see ``PP``). Alpha
connectomes for every measure (:func:`precisionwear.eeg.eeg_study`) are
fingerprinted (:func:`precisionwear.longitudinal.fingerprint`, 500
permutations). The planted truth is that there is no individual brain
connectivity to identify, so accuracy should be at chance (3/31).

(c) Positive control: one shared head, but each person has their own pair of
lagged couplings, stable across their sessions; robust measures should now
identify people.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

import _common as C
from _common import style

NAME = "e08_eeg"
TITLE = "EEG volume conduction"
OUTPUTS = {
    "e08_eeg.pdf/.png": "Figure E8: measure catalogue under pure mixing vs lagged coupling; fingerprint accuracy "
                        "from head geometry only and from genuine individual coupling, per measure.",
    "e08_catalogue.csv": "Per seed x measure: robust flag, mean |value| under pure mixing and across coupled pairs.",
    "e08_fingerprint.csv": "Per seed x scenario x measure: identification accuracy, chance, permutation p.",
}

PP = dict(mains=None, min_clean_seconds=0, amplitude_uv=400.0)
"""Preprocessing for the synthetic cohorts. Their amplitude scale is arbitrary (channel SD up to ~40 uV in
the positive control, whose coupled sources carry extra alpha), which trips the default 150 uV
peak-to-peak artefact threshold on artefact-free data and drops whole recordings; the threshold is raised
for both scenarios alike so that every simulated session is analysed."""


def catalogue(seed: int) -> pd.DataFrame:
    from precisionwear.eeg import volume_conduction_check
    return volume_conduction_check(rng=seed).assign(seed=seed)


def fingerprints(arg) -> list[dict]:
    from helpers_eeg import cohort
    from precisionwear.eeg import MEASURES, eeg_study
    from precisionwear.longitudinal import fingerprint
    scenario, seed = arg
    kw = dict(same_head=True, coupling_per_subject=True) if scenario == "individual coupling" else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        st = eeg_study(cohort(rng=seed, **kw), measures=list(MEASURES), bands=("alpha",), preprocess_kw=PP)
    rows = []
    for m, d in MEASURES.items():
        fp = fingerprint(st, ("eeg", "rest", f"{m}_alpha"), n_perm=500, rng=seed)
        rows.append(dict(scenario=scenario, seed=seed, measure=m, robust=d.robust, accuracy=fp.id_accuracy,
                         chance=fp.chance, p=fp.pval))
    return rows


def run(ctx: C.Context) -> dict:
    K = pd.concat(ctx.map(catalogue, list(range(ctx.n(40, 3)))), ignore_index=True)
    ctx.table(K, "e08_catalogue")
    ns = ctx.n(16, 2)
    F = pd.DataFrame([r for rows in ctx.map(fingerprints, [(s, 100 + i + (0 if s == "heads only" else 500))
                                                           for s in ("heads only", "individual coupling")
                                                           for i in range(ns)]) for r in rows])
    ctx.table(F, "e08_fingerprint")
    plot(ctx, K, F)
    k = K.groupby("measure")[["mixing", "lagged"]].mean()
    f = F.groupby(["scenario", "measure"]).agg(accuracy=("accuracy", "mean"), sig=("p", lambda p: (p < 0.05).mean()))
    return {"catalogue_mixing": {m: C.r4(v) for m, v in k["mixing"].items()},
            "catalogue_lagged": {m: C.r4(v) for m, v in k["lagged"].items()},
            "chance": C.r4(F["chance"].iloc[0]),
            "heads_only_accuracy": {m: C.r4(v) for m, v in f.loc["heads only", "accuracy"].items()},
            "heads_only_p_lt_0.05": {m: C.r4(v) for m, v in f.loc["heads only", "sig"].items()},
            "individual_coupling_accuracy": {m: C.r4(v) for m, v in f.loc["individual coupling", "accuracy"].items()}}


def plot(ctx, K, F) -> None:
    from precisionwear.eeg import MEASURES
    order = sorted(MEASURES, key=lambda m: (MEASURES[m].robust, m))
    fig, axes = style.figure(1, 3, height=2.4)
    ax = axes[0]
    x = np.arange(len(order))
    for j, (col, name) in enumerate((("mixing", "pure mixing (truth: 0)"), ("lagged", "lagged coupling (truth: > 0)"))):
        g = K.groupby("measure")[col].agg(["mean", "std"]).reindex(order)
        ax.bar(x + (j - 0.5) * 0.38, g["mean"], width=0.36, color=style.SERIES[j], label=name)
        ax.errorbar(x + (j - 0.5) * 0.38, g["mean"], yerr=g["std"], fmt="none", ecolor=style.INK, lw=0.7)
    ax.set_xticks(x, order, rotation=40, ha="right")
    ax.axvline(sum(not MEASURES[m].robust for m in order) - 0.5, color=style.INK_MUTED, lw=0.7, ls=":")
    ax.set_ylabel("mean |connectivity| (± SD over seeds)")
    ax.set_title("Measures under mixing vs coupling")
    ax.legend(loc="upper center", fontsize=5.5, ncol=1)
    ax.set_ylim(0, 1.45)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.text(-0.3, 1.04, "zero-lag", fontsize=6, color=style.INK_SECONDARY)
    ax.text(sum(not MEASURES[m].robust for m in order) - 0.3, 1.04, "robust", fontsize=6, color=style.INK_SECONDARY)

    for ax, sc in zip(axes[1:], ("heads only", "individual coupling")):
        q = F[F.scenario == sc]
        for i, m in enumerate(order):
            a = q[q.measure == m]["accuracy"].to_numpy()
            jitter = np.random.default_rng(i).uniform(-0.15, 0.15, a.size)
            c = style.SERIES[0] if MEASURES[m].robust else style.SERIES[1]
            ax.scatter(i + jitter, a, s=6, color=c, alpha=0.6, lw=0)
            ax.plot([i - 0.3, i + 0.3], [a.mean()] * 2, color=style.INK, lw=1.1)
        style.nominal(ax, q["chance"].iloc[0], label=f"chance {q['chance'].iloc[0]:.3f}")
        ax.set_xticks(range(len(order)), order, rotation=40, ha="right")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("identification accuracy")
        ax.set_title("Heads differ, brains identical" if sc == "heads only" else "Same head, individual coupling")
        ax.legend(loc="upper right" if sc == "heads only" else "lower left", fontsize=5.5)
    style.label_panels(axes)
    ctx.figure(fig, NAME)


if __name__ == "__main__":
    C.main(__import__(__name__))
