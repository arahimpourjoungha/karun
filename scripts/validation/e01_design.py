"""E1. Design gating: which analyses each of the five designs supports, and the fingerprint-chance pitfall.

Design
------
(a) One simulated study per design, all from :func:`precisionwear.simulate.null_config`
with one task and fNIRS only:

=================  ==========================================================
session            1 person, 1 session (a 2-session study cut to session 1)
precision          1 person, 20 sessions
precisiongroup     10 people (one arm), 16 sessions; and again with 4 people
group              30 people, 2 sessions each (median below 3)
casecontrol        12 people in two arms of 6, 16 sessions
=================  ==========================================================

:func:`precisionwear.design.available` is asked about every catalogued
analysis; each cell is available, refused because the design does not define
the analysis, or refused because the design defines it but the data are too
few (with the reason the gate gives).

(b) Fingerprinting chance under the null. Maps with no person effect at all
(``var_p = var_pc = 0``, :func:`helpers_longitudinal.map_study`, 30 elements)
for n people x k sessions. Identification is nearest-neighbour among all
other *sessions*, so chance is ``(k - 1) / (n k - 1)``, not the naive
``1 / (n - 1)``. Mean null accuracy over replicates (with 95% CI) is set
against both, and the permutation p value's false-positive rate at 0.05 is
reported.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import _common as C
from _common import style

NAME = "e01_design"
TITLE = "Design gating and fingerprint chance"
OUTPUTS = {
    "e01_design.pdf/.png": "Figure E1: analyses x designs gate matrix (a) and fingerprint chance under the null (b).",
    "e01_gate.csv": "Every analysis x design: ok, reason class (available / undefined for design / too few data) and "
                    "the gate's full reason.",
    "e01_fingerprint_null.csv": "Per (n_subjects, n_sessions): naive 1/(n-1) chance, pool-based chance, mean null "
                                "accuracy with 95% CI, permutation false-positive rate at 0.05 with Wilson CI.",
}

DESIGNS = ("session", "precision", "precisiongroup", "precisiongroup, 4 people", "group", "casecontrol")


def design_studies() -> dict:
    from precisionwear.simulate import null_config, simulate_study

    def sim(n_subjects, n_sessions, groups, seed):
        cfg = null_config(n_subjects=n_subjects, n_sessions=n_sessions, tasks=("NBack",), groups=groups,
                          minute_coverage="none", seed=seed)
        cfg.brain.eeg = False
        return simulate_study(cfg).study

    one = {"control": 1.0}
    s = sim(1, 2, one, 1)
    out = {"session": C.subset_sessions(s, s.sessions[s.sessions["session"] == "1"]),
           "precision": sim(1, 20, one, 2), "precisiongroup": sim(10, 16, one, 3), "group": sim(30, 2, one, 4),
           "casecontrol": sim(12, 16, {"control": 0.5, "patient": 0.5}, 5),
           "precisiongroup, 4 people": sim(4, 16, one, 6)}
    return out


def gate_table() -> pd.DataFrame:
    from precisionwear.design import available, infer_design
    rows = []
    for d, st in design_studies().items():
        inferred = infer_design(st).id
        assert inferred == d.split(",")[0], (d, inferred)
        for r in available(st).itertuples():
            kind = "available" if r.ok else ("undefined" if "is not defined for" in r.reason else "too few data")
            rows.append(dict(design=d, analysis=r.analysis, ok=bool(r.ok), kind=kind, reason=r.reason))
    return pd.DataFrame(rows)


def fingerprint_null(arg) -> dict:
    from helpers_longitudinal import MAP_KEY, map_study
    from precisionwear.longitudinal import fingerprint
    n, k, seed = arg
    rng = np.random.default_rng(seed)
    st = map_study(rng, n, k, 30, var_p=0.0, var_pc=0.0, var_c=1.0, var_e=1.0)
    fp = fingerprint(st, MAP_KEY, n_perm=400, rng=seed)
    return dict(n_subjects=n, n_sessions=k, seed=seed, accuracy=fp.id_accuracy, chance=fp.chance, p=fp.pval)


def run(ctx: C.Context) -> dict:
    gate = gate_table()
    ctx.table(gate, "e01_gate")

    reps = ctx.n(300, 20)
    grid = [(n, k) for k in (3, 4, 8) for n in (2, 3, 4, 6, 8, 12, 16)]
    res = pd.DataFrame(ctx.map(fingerprint_null, [(n, k, 10_000 * i + r) for i, (n, k) in enumerate(grid)
                                                  for r in range(reps)], chunksize=8))
    rows = []
    for (n, k), g in res.groupby(["n_subjects", "n_sessions"]):
        acc = C.mean_ci(g["accuracy"])
        fpr = C.rate(g["p"] < 0.05)
        rows.append(dict(n_subjects=n, n_sessions=k, naive_chance=1 / (n - 1), pool_chance=(k - 1) / (n * k - 1),
                         reported_chance=g["chance"].iloc[0], null_accuracy=acc["mean"], null_lo=acc["lo"],
                         null_hi=acc["hi"], fpr=fpr["rate"], fpr_lo=fpr["lo"], fpr_hi=fpr["hi"], n_rep=len(g)))
    fp = pd.DataFrame(rows)
    ctx.table(fp, "e01_fingerprint_null")
    plot(ctx, gate, fp)

    by = gate.groupby("design")["ok"].sum().reindex(list(DESIGNS))
    worst = fp.assign(gap=lambda d: (d["null_accuracy"] - d["pool_chance"]).abs()).sort_values("gap").iloc[-1]
    two = fp.query("n_subjects == 2 and n_sessions == 4").iloc[0]
    return {"n_analyses": int(gate["analysis"].nunique()),
            "available_per_design": {d: int(v) for d, v in by.items()},
            "chance_reported_equals_pool": bool(np.allclose(fp["reported_chance"], fp["pool_chance"])),
            "max_abs_null_accuracy_minus_pool_chance": C.r4(worst["gap"]),
            "two_people_four_sessions": {"naive": C.r4(two["naive_chance"]), "pool": C.r4(two["pool_chance"]),
                                         "null_accuracy": C.r4(two["null_accuracy"])},
            "fingerprint_perm_fpr_mean": C.r4(fp["fpr"].mean()),
            "fingerprint_perm_fpr_max": C.r4(fp["fpr"].max())}


def plot(ctx: C.Context, gate: pd.DataFrame, fp: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    style.use()
    fig = plt.figure(figsize=(style.WIDTH, 4.5), layout="constrained")
    gs = fig.add_gridspec(2, 3, width_ratios=[1.35, 1, 1])
    ax = fig.add_subplot(gs[:, 0])
    order = list(dict.fromkeys(gate["analysis"]))
    code = {"available": 0, "too few data": 1, "undefined": 2}
    M = gate.pivot(index="analysis", columns="design", values="kind").reindex(index=order, columns=list(DESIGNS))
    ax.imshow(M.replace(code).to_numpy(float), cmap=ListedColormap([style.GOOD, "#f2c86b", style.REFUSED]),
              vmin=-0.5, vmax=2.5, aspect="auto", interpolation="nearest")
    names = {"precisiongroup": "precision\ngroup", "precisiongroup, 4 people": "precision\ngroup, 4",
             "casecontrol": "case-\ncontrol"}
    ax.set_xticks(range(len(DESIGNS)), [names.get(d, d) for d in DESIGNS], fontsize=5.3, rotation=35, ha="left",
                  rotation_mode="anchor")
    ax.set_yticks(range(len(order)), [a.replace("_", " ") for a in order], fontsize=6)
    ax.tick_params(length=0)
    ax.grid(False)
    ax.set_xticks(np.arange(-0.5, len(DESIGNS)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(order)), minor=True)
    ax.grid(which="minor", color="white", lw=1.2)
    ax.tick_params(which="minor", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.xaxis.tick_top()
    ax.legend(handles=[Patch(color=style.GOOD, label="available"), Patch(color="#f2c86b", label="defined, too few data"),
                       Patch(color=style.REFUSED, label="undefined for design")],
              loc="upper center", bbox_to_anchor=(0.5, -0.005), ncol=1, fontsize=6)
    ax.set_title("Analyses the design gate allows", pad=24)

    axes = [fig.add_subplot(gs[r, c]) for r in range(2) for c in (1, 2)]
    for ax_, k in zip(axes[:3], (3, 4, 8)):
        q = fp[fp["n_sessions"] == k]
        n = q["n_subjects"].to_numpy()
        ax_.plot(n, q["naive_chance"], color=style.SERIES[1], marker="s", ms=3, label="naive 1/(n-1)")
        ax_.plot(n, q["pool_chance"], color=style.TRUTH, ls="--", lw=0.9, label="pool chance (k-1)/(nk-1)")
        ax_.errorbar(n, q["null_accuracy"], yerr=C.yerr(q["null_accuracy"], q["null_lo"], q["null_hi"]),
                     color=style.SERIES[0], marker="o", ms=3.5, lw=0, elinewidth=1, label="simulated null accuracy")
        ax_.set_title(f"{k} sessions per person")
        ax_.set_xlabel("people (n)")
        ax_.set_ylabel("identification accuracy")
        ax_.set_ylim(0, 1.05)
    axes[0].legend(loc="upper right", fontsize=6)
    ax_ = axes[3]
    for j, k in enumerate((3, 4, 8)):
        q = fp[fp["n_sessions"] == k]
        x = q["n_subjects"].to_numpy() + (j - 1) * 0.25
        ax_.errorbar(x, q["fpr"], yerr=C.yerr(q["fpr"], q["fpr_lo"], q["fpr_hi"]), color=style.SERIES[j],
                     marker="o", ms=3, lw=0, elinewidth=1, label=f"k = {k}")
    style.nominal(ax_, 0.05)
    ax_.set_ylim(0, 0.2)
    ax_.set_xlabel("people (n)")
    ax_.set_ylabel("P(p < 0.05) under null")
    ax_.set_title("Permutation test false positives")
    ax_.legend(loc="upper center", ncol=3, fontsize=6, handletextpad=0.2, columnspacing=0.8)
    style.label_panels([fig.axes[0], *axes])
    ctx.figure(fig, NAME)


if __name__ == "__main__":
    C.main(__import__(__name__))
