"""E12. fNIRS scalp physiology: false positives, power, direction, and fingerprinting from physiology.

Every recording is channel-level resting state from
:func:`precisionwear.simulate.resting_state` on the full headband (31 long
and 6 short channels), 300 s at 4 Hz: AR(5) brain noise per channel, a
systemic signal (slow drift, Mayer waves, respiration, cardiac pulse) that
every channel sees through its own spatial weight, optional motion (spikes
and baseline shifts) and planted connections. Connectivity is
:func:`wnirs.analysis.connectivity` (``'pearson'``: AR-prewhitened Pearson,
the default; ``'partial'``: prewhitened partial correlation conditioned on
the short channels, the other long channels, or both, each robust or
least squares) and :func:`wnirs.analysis.granger`.

Design
------
(a) No brain coupling at all. Three scenarios: AR noise only; plus systemic
physiology; plus physiology and motion (4 spikes, 2 shifts). False-positive
rate at alpha 0.05 over the 465 long-channel pairs of each recording, per
method (Lanka, Bortfeld & Huppert 2022 report this comparison). Conditioning
on the long channels or on both sets is slow (every pair has its own
conditioning set), so those methods use fewer recordings.

(b) Physiology and motion with 12 planted zero-lag edges (coupling 0.35).
ROC of the signed -log10 p over planted versus unplanted pairs, and power at
a *matched* false-positive rate of 5% (threshold at the 95th percentile of
each method's own null pairs), next to power and false positives at the
nominal p < 0.05.

(c) Physiology and mild motion (2 spikes) with 6 directed lagged edges
(source -> target, one sample = 250 ms) and 6 zero-lag edges (coupling 0.6).
Classical and modified (zero-lag) Granger causality conditioned on the
short channels: detection rate of lagged edges in the planted direction and
in reverse, of zero-lag edges (each direction counted), and of directed
pairs with no edge.

(d) Fingerprinting from physiology. 8 people x 4 sessions. *Physiology
differs*: everyone has the same brain (the same 6 zero-lag edges) but their
own spatial weights of the systemic signal, stable across their sessions,
with the systemic amplitude varying session to session. *Brain differs*
(positive control): one set of spatial weights for everyone, but each person
has 8 zero-lag edges of their own, stable across sessions. Identification
accuracy (nearest-neighbour session, :func:`wnirs.analysis.reliability.fingerprint`
on the Fisher-z upper triangles, 500 label permutations) of Pearson and of
partial correlation on the short channels. The planted truth: in the first
scenario there is nothing about the brain to identify, so a method that
identifies people there is identifying their scalp physiology; in the
second there is.

``--quick`` uses a 12 long + 4 short channel layout and few recordings.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import _common as C
from _common import style

NAME = "e12_fnirs_physiology"
TITLE = "fNIRS scalp physiology"
OUTPUTS = {
    "e12_fnirs_physiology.pdf/.png": "Figure E12: false-positive rate per connectivity method and scenario; ROC and "
                                     "power at matched FPR; Granger direction recovery; fingerprint accuracy "
                                     "when only physiology, or only the brain, differs between people.",
    "e12_fpr.csv": "Per scenario x seed x method: false-positive rate at alpha 0.05 over the long-channel pairs.",
    "e12_power.csv": "Per seed x method: AUC, nominal FPR and power (p < 0.05), with planted zero-lag edges.",
    "e12_roc.csv": "Per method: pooled ROC curve (fpr, tpr) and power at matched 5% FPR.",
    "e12_granger.csv": "Per seed x Granger form x edge category: proportion of directed pairs with p < 0.05.",
    "e12_fingerprint.csv": "Per scenario x seed x method: identification accuracy, chance, permutation p.",
}

FS, DURATION, ALPHA = 4.0, 300.0, 0.05
SCENARIOS = {"AR noise": dict(systemic=0.0),
             "+ physiology": dict(),
             "+ physiology + motion": dict(motion=4, shifts=2)}
METHODS = {"Pearson": dict(method="pearson"),
           "short": dict(method="partial", condition_on="short"),
           "short LS": dict(method="partial", condition_on="short", robust=False),
           "long": dict(method="partial", condition_on="long"),
           "long LS": dict(method="partial", condition_on="long", robust=False),
           "both": dict(method="partial", condition_on="both"),
           "both LS": dict(method="partial", condition_on="both", robust=False)}
"""Connectivity methods; 'LS' is least squares (robust=False), the others robust (bisquare)."""
FAST = ("Pearson", "short", "short LS")
FP_METHODS = ("Pearson", "short", "short LS")


def layout(quick: bool) -> dict:
    return dict(n_long=12, n_short=4) if quick else dict(layout="full")


def _upper(M: np.ndarray) -> np.ndarray:
    return M[np.triu_indices_from(M, 1)]


# ---- (a) false-positive rate ----------------------------------------------------------------------

def fpr_task(arg) -> list[dict]:
    from wnirs.analysis import connectivity
    from precisionwear.simulate import resting_state
    scenario, seed, methods, quick = arg
    hb, _ = resting_state(fs=FS, duration=DURATION, rng=seed, **layout(quick), **SCENARIOS[scenario])
    return [dict(scenario=scenario, seed=seed, method=m, fpr=float(np.mean(_upper(connectivity(hb, **METHODS[m]).P)
                                                                          < ALPHA)))
            for m in methods]


# ---- (b) power at matched FPR ---------------------------------------------------------------------

def power_task(arg) -> pd.DataFrame:
    from wnirs.analysis import connectivity
    from precisionwear.simulate import resting_state
    from precisionwear.simulate.fnirs_rest import random_edges
    seed, quick = arg
    lay = layout(quick)
    edges = random_edges(lay.get("n_long", 31), 6 if quick else 12, seed)
    hb, truth = resting_state(fs=FS, duration=DURATION, rng=seed, zero_lag=edges, coupling=0.35, motion=4,
                              shifts=2, **lay)
    planted = _upper(truth.adjacency(hb.is_long.sum()))
    rows = []
    for m in ("Pearson", "short", "short LS"):
        c = connectivity(hb, **METHODS[m])
        p, r = _upper(c.P), _upper(c.R)
        rows.append(pd.DataFrame({"seed": seed, "method": m, "planted": planted, "p": p,
                                  "score": -np.log10(np.maximum(p, 1e-300)) * np.sign(r)}))
    return pd.concat(rows, ignore_index=True)


def roc(score: np.ndarray, planted: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """ROC curve (fpr, tpr) of ``score`` for ``planted`` and the AUC (Mann-Whitney)."""
    from scipy import stats
    order = np.argsort(-score, kind="stable")
    y = planted[order]
    tpr = np.r_[0, np.cumsum(y) / max(y.sum(), 1)]
    fpr = np.r_[0, np.cumsum(~y) / max((~y).sum(), 1)]
    ranks = stats.rankdata(score)
    n1, n0 = planted.sum(), (~planted).sum()
    auc = (ranks[planted].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1)
    return fpr, tpr, float(auc)


def matched_power(score: np.ndarray, planted: np.ndarray, level: float = ALPHA) -> float:
    thr = np.quantile(score[~planted], 1 - level)
    return float(np.mean(score[planted] > thr))


# ---- (c) Granger ----------------------------------------------------------------------------------

def granger_task(arg) -> list[dict]:
    from wnirs.analysis import granger
    from precisionwear.simulate import resting_state
    from precisionwear.simulate.fnirs_rest import random_edges
    seed, quick = arg
    lay = layout(quick)
    L = lay.get("n_long", 31)
    k = 3 if quick else 6
    rng = np.random.default_rng(seed)
    pairs = random_edges(L, 2 * k, rng)
    lag_pairs, zl = pairs[:k], pairs[k:]
    lagged = [(j, i, 1) if rng.random() < 0.5 else (i, j, 1) for i, j in lag_pairs]
    hb, truth = resting_state(fs=FS, duration=DURATION, rng=seed, zero_lag=zl, lagged=lagged, coupling=0.6,
                              motion=2, **lay)
    touched = truth.adjacency(L)
    cat = np.full((L, L), "", dtype=object)
    cat[~touched] = "no edge"
    for i, j in zl:
        cat[i, j] = cat[j, i] = "zero-lag"
    for t, s, _ in lagged:
        cat[t, s], cat[s, t] = "lagged, planted direction", "lagged, reverse"
    np.fill_diagonal(cat, "")
    rows = []
    for form, zero_lag in (("classical", False), ("modified", True)):
        P = granger(hb, zero_lag=zero_lag).P
        for c in ("lagged, planted direction", "lagged, reverse", "zero-lag", "no edge"):
            sel = cat == c
            rows.append(dict(seed=seed, form=form, category=c, rate=float(np.mean(P[sel] < ALPHA)),
                             n=int(sel.sum())))
    return rows


# ---- (d) fingerprinting ---------------------------------------------------------------------------

def fingerprint_task(arg) -> list[dict]:
    from wnirs.analysis import connectivity
    from wnirs.analysis.reliability import fingerprint
    from precisionwear.simulate import rest_cohort
    scenario, seed, quick = arg
    lay = layout(quick)
    L = lay.get("n_long", 31)
    shared = [(0, 1), (2, 5), (L // 2, L // 2 + 1), (3, L - 1), (4, L - 3), (6, 9)]
    n_sub, n_ses = (4, 3) if quick else (8, 4)
    recs, truth = rest_cohort(n_sub, n_ses, differ="physiology" if scenario == "physiology differs" else "brain",
                              shared_edges=shared, n_edges=8 if not quick else 4, rng=seed, fs=FS,
                              duration=DURATION if not quick else 200.0, **lay)
    subject = truth["subject"].to_numpy()
    task = np.full(subject.size, "Rest")
    rows = []
    for m in ("Pearson", "short"):
        V = np.column_stack([_upper(connectivity(hb, **METHODS[m]).Z) for hb in recs])
        fp = fingerprint(V, subject, task, n_perm=500, rng=seed)
        rows.append(dict(scenario=scenario, seed=seed, method=m, accuracy=fp.id_accuracy, chance=fp.chance,
                         p=fp.pval, within=fp.mean_within, between=fp.mean_between))
    return rows


# ---- run ------------------------------------------------------------------------------------------

def run(ctx: C.Context) -> dict:
    q = ctx.quick
    slow = [m for m in METHODS if m not in FAST]
    n_fast, n_slow = ctx.n(24, 2), ctx.n(4, 1)
    tasks = [(sc, 1000 + i, [m], q) for sc in SCENARIOS for i in range(n_slow) for m in slow]
    tasks += [(sc, 1000 + i, list(FAST), q) for sc in SCENARIOS for i in range(n_fast)]
    A = pd.DataFrame([r for rows in ctx.map(fpr_task, tasks) for r in rows])
    ctx.table(A, "e12_fpr")

    E = pd.concat(ctx.map(power_task, [(2000 + i, q) for i in range(ctx.n(20, 2))]), ignore_index=True)
    per_seed, curves, matched = [], [], {}
    for (seed, m), g in E.groupby(["seed", "method"]):
        pl = g["planted"].to_numpy(bool)
        per_seed.append(dict(seed=seed, method=m, auc=roc(g["score"].to_numpy(), pl)[2],
                             fpr_nominal=float(np.mean(g["p"].to_numpy()[~pl] < ALPHA)),
                             power_nominal=float(np.mean(g["p"].to_numpy()[pl] < ALPHA))))
    for m, g in E.groupby("method"):
        pl, s = g["planted"].to_numpy(bool), g["score"].to_numpy()
        fpr, tpr, auc = roc(s, pl)
        matched[m] = matched_power(s, pl)
        grid = np.linspace(0, 1, 201)
        curves.append(pd.DataFrame({"method": m, "fpr": grid, "tpr": np.interp(grid, fpr, tpr), "auc": auc,
                                    "power_matched_fpr": matched[m]}))
    B, R = pd.DataFrame(per_seed), pd.concat(curves, ignore_index=True)
    ctx.table(B, "e12_power")
    ctx.table(R, "e12_roc")

    G = pd.DataFrame([r for rows in ctx.map(granger_task, [(3000 + i, q) for i in range(ctx.n(16, 2))])
                      for r in rows])
    ctx.table(G, "e12_granger")

    F = pd.DataFrame([r for rows in ctx.map(fingerprint_task, [(sc, 4000 + i + (0 if sc == "physiology differs"
                                                                                 else 500), q)
                                                                for sc in ("physiology differs", "brain differs")
                                                                for i in range(ctx.n(12, 2))])
                      for r in rows])
    ctx.table(F, "e12_fingerprint")
    plot(ctx, A, R, B, G, F)

    a = A.groupby(["scenario", "method"])["fpr"].mean()
    b = B.groupby("method")[["auc", "fpr_nominal", "power_nominal"]].mean()
    g = G.groupby(["form", "category"])["rate"].mean()
    f = F.groupby(["scenario", "method"]).agg(accuracy=("accuracy", "mean"), sig=("p", lambda p: (p < 0.05).mean()))
    return {"fpr": {sc: {m: C.r4(a[sc, m]) for m in METHODS if (sc, m) in a.index} for sc in SCENARIOS},
            "auc": {m: C.r4(v) for m, v in b["auc"].items()},
            "power_matched_fpr_0.05": {m: C.r4(v) for m, v in matched.items()},
            "power_nominal": {m: C.r4(v) for m, v in b["power_nominal"].items()},
            "fpr_nominal_with_edges": {m: C.r4(v) for m, v in b["fpr_nominal"].items()},
            "granger": {form: {c: C.r4(g[form, c]) for c in g.loc[form].index} for form in ("classical", "modified")},
            "fingerprint_chance": C.r4(F["chance"].mean()),
            "fingerprint_accuracy": {sc: {m: C.r4(f.loc[(sc, m), "accuracy"]) for m in ("Pearson", "short")}
                                     for sc in ("physiology differs", "brain differs")},
            "fingerprint_p_lt_0.05": {sc: {m: C.r4(f.loc[(sc, m), "sig"]) for m in ("Pearson", "short")}
                                      for sc in ("physiology differs", "brain differs")}}


# ---- figure ---------------------------------------------------------------------------------------

LABEL = {"Pearson": "Pearson", "short": "partial\nshort", "short LS": "partial\nshort LS", "long": "partial\nlong",
         "long LS": "partial\nlong LS", "both": "partial\nboth", "both LS": "partial\nboth LS"}


def plot(ctx, A, R, B, G, F) -> None:
    import matplotlib.pyplot as plt
    style.use()
    fig = plt.figure(figsize=(style.WIDTH, 4.9), layout="constrained")
    ax = fig.subplot_mosaic([["a", "a", "b"], ["c", "d", "d"]])
    axes = [ax[k] for k in "abcd"]

    # (a) false-positive rates
    a = axes[0]
    order = list(METHODS)
    x = np.arange(len(order))
    wd = 0.26
    for j, sc in enumerate(SCENARIOS):
        s = C.summarise(A[A.scenario == sc], ["method"], "fpr").set_index("method").reindex(order)
        xs = x + (j - 1) * wd
        a.bar(xs, s["mean"].clip(lower=1e-3), width=wd * 0.95, color=style.SERIES[j], label=sc)
        a.errorbar(xs, s["mean"], yerr=C.yerr(s["mean"], s["lo"].fillna(s["mean"]), s["hi"].fillna(s["mean"])),
                   fmt="none", ecolor=style.INK, lw=0.6)
    style.nominal(a, ALPHA, label="nominal 0.05")
    a.set_yscale("log")
    a.set_ylim(5e-3, 5.0)
    a.set_yticks([0.01, 0.05, 0.1, 0.5, 1.0], ["0.01", "0.05", "0.1", "0.5", "1"])
    a.set_xticks(x, [LABEL[m] for m in order])
    a.set_ylabel("false-positive rate (no coupling)")
    a.set_title("False positives without brain coupling")
    a.legend(loc="upper center", ncol=4, fontsize=5.8, bbox_to_anchor=(0.5, 1.0))

    # (b) ROC
    b = axes[1]
    pm = R.groupby("method")["power_matched_fpr"].first()
    for j, m in enumerate(("Pearson", "short", "short LS")):
        r = R[R.method == m]
        b.plot(r["fpr"], r["tpr"], color=style.SERIES[[0, 2, 3][j]],
               label=f"{LABEL[m].replace(chr(10), ' ')}: {pm[m]:.2f}")
    b.axvline(ALPHA, color=style.TRUTH, ls="--", lw=0.8, zorder=0.5)
    b.plot([0, 1], [0, 1], color=style.INK_MUTED, lw=0.6, ls=":", zorder=0)
    b.set_xlim(0, 0.5)
    b.set_ylim(0, 1.02)
    b.set_xlabel("false-positive rate")
    b.set_ylabel("true-positive rate")
    b.set_title("Planted zero-lag edges")
    b.legend(loc="lower right", fontsize=5.6, title="power at 5% FPR", title_fontsize=5.6)

    # (c) Granger
    c = axes[2]
    cats = ["lagged, planted direction", "lagged, reverse", "zero-lag", "no edge"]
    names = ["lagged\nplanted dir.", "lagged\nreverse", "zero-lag", "no edge"]
    x = np.arange(len(cats))
    for j, form in enumerate(("classical", "modified")):
        s = C.summarise(G[G.form == form], ["category"], "rate").set_index("category").reindex(cats)
        xs = x + (j - 0.5) * 0.38
        c.bar(xs, s["mean"], width=0.36, color=style.SERIES[[4, 6][j]], label=f"{form} Granger")
        c.errorbar(xs, s["mean"], yerr=C.yerr(s["mean"], s["lo"].fillna(s["mean"]), s["hi"].fillna(s["mean"])),
                   fmt="none", ecolor=style.INK, lw=0.6)
    style.nominal(c, ALPHA)
    c.set_xticks(x, names)
    c.set_ylim(0, 1.32)
    c.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    c.set_ylabel("proportion p < 0.05")
    c.set_title("Directed (Granger) recovery")
    c.legend(loc="upper center", ncol=2, fontsize=5.8)

    # (d) fingerprinting
    d = axes[3]
    groups = [("physiology differs", "Pearson"), ("physiology differs", "short"), ("brain differs", "Pearson"),
              ("brain differs", "short")]
    for i, (sc, m) in enumerate(groups):
        v = F[(F.scenario == sc) & (F.method == m)]["accuracy"].to_numpy()
        jit = np.random.default_rng(i).uniform(-0.15, 0.15, v.size)
        col = style.SERIES[0] if m == "Pearson" else style.SERIES[2]
        d.scatter(i + jit, v, s=7, color=col, alpha=0.7, lw=0)
        d.plot([i - 0.3, i + 0.3], [v.mean()] * 2, color=style.INK, lw=1.1)
    style.nominal(d, F["chance"].mean(), label=f"chance {F['chance'].mean():.3f}")
    d.axvline(1.5, color=style.INK_MUTED, lw=0.6, ls=":")
    d.set_xticks(range(4), ["Pearson", "partial\nshort", "Pearson", "partial\nshort"])
    d.set_xlim(-0.6, 3.6)
    d.set_ylim(0, 1.18)
    d.text(0.5, 1.09, "physiology differs,\nbrains identical", ha="center", va="center", fontsize=6,
           color=style.INK_SECONDARY)
    d.text(2.5, 1.09, "brains differ,\nphysiology identical", ha="center", va="center", fontsize=6,
           color=style.INK_SECONDARY)
    d.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    d.set_ylabel("identification accuracy")
    d.set_title("Fingerprinting people")
    d.legend(loc="center left", fontsize=5.8, bbox_to_anchor=(0.0, 0.62))
    style.label_panels(axes)
    ctx.figure(fig, NAME)


if __name__ == "__main__":
    C.main(__import__(__name__))
