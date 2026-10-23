"""E11. Multimodal forecasting: skill against honest baselines, the oracle ceiling, attribution and leakage.

Design
------
The forecasting validation of ``scripts/ml_validate.py`` (its ``run`` and
``leakage_demo``), repeated over seeds in parallel. Each study is simulated
with :func:`~precisionwear.simulate.demo_study` (VAR state dynamics with
cross-lags, wristband couplings, treatment) or
:func:`~precisionwear.simulate.null_study` (only each state's own
autoregression), 16 people x 30 sessions with minute-level wristband data on
every day. The target is tomorrow's EMA mood composite (happy - sad) built
by :func:`precisionwear.ml.daily_panel`; predictors are lags 1-2 of every
modality (:func:`precisionwear.ml.make_dataset`).

Models: the *oracle* (person-specific linear model on the true conditional
expectation of tomorrow's latent state, the planted ceiling), idiographic
history-only and elastic-net models (``within`` protocol), pooled ridge on
all modalities and on daily modalities only, gradient boosting and the
sequence network (``loso`` and ``hybrid``). Skill is ``1 - MSE / MSE_baseline``
against persistence, the person's running mean and the person's running
AR(1), averaged over subjects (:func:`precisionwear.ml.benchmark`); uncertainty
is the t interval over seeds.

Attribution: refit-based modality ablation (drop one modality; add one to
history only) and within-person permutation importance of the pooled ridge
model, demo versus null. Leakage: a same-day copy of the target must be
refused; a noisy copy disguised as a lag-1 wristband feature must be flagged
by :func:`precisionwear.ml.audit_leakage`, and it beats the oracle (which is
impossible without leakage).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import _common as C
from _common import style

NAME = "e11_forecasting"
TITLE = "Multimodal forecasting"
OUTPUTS = {
    "e11_forecasting.pdf/.png": "Figure E11: skill vs person AR(1), persistence and person mean per model and protocol "
                                "(demo vs null, oracle ceiling), modality ablation, permutation importance, leakage.",
    "e11_skill.csv": "Per study x seed x model x protocol x baseline: skill and its across-subject CI (benchmark output).",
    "e11_skill_summary.csv": "Per study x model x protocol x baseline: mean skill over seeds with t interval.",
    "e11_ablation.csv": "Per study x seed x variant (drop/add) x modality: skill change and its tests.",
    "e11_permutation.csv": "Per study x seed x modality group: permutation importance and its tests.",
    "e11_leakage.csv": "Per demo seed: lag-0 refusal, audit flag of the disguised copy, leaky and oracle skill vs AR(1).",
}

MODEL_ORDER = [("oracle", "within"), ("idio_history", "within"), ("idio_enet", "within"), ("pooled_ridge", "loso"),
               ("pooled_ridge", "hybrid"), ("pooled_ridge_daily", "loso"), ("pooled_ridge_daily", "hybrid"),
               ("pooled_gbm", "loso"), ("pooled_gbm", "hybrid"), ("net", "loso"), ("net", "hybrid"),
               ("net_daily", "loso"), ("net_daily", "hybrid")]


def one(arg) -> dict:
    import torch
    import ml_validate as mv
    torch.set_num_threads(1)
    kind, seed, n_subjects, n_sessions, net = arg
    r = mv.run(kind, seed, n_subjects, n_sessions, "mood", net)
    out = {k: r[k] for k in ("skill", "ablation", "permutation")}
    if kind == "demo":
        out["leakage"] = mv.leakage_demo(r["ds"]).assign(seed=seed)
    return out


def run(ctx: C.Context) -> dict:
    seeds = range(ctx.n(5, 1))
    size = (8, 24) if ctx.quick else (16, 30)
    jobs = [(k, s, *size, not ctx.quick) for k in ("demo", "null") for s in seeds]
    out = ctx.map(one, jobs)
    SK = pd.concat([o["skill"] for o in out], ignore_index=True)
    AB = pd.concat([o["ablation"] for o in out], ignore_index=True)
    PI = pd.concat([o["permutation"] for o in out], ignore_index=True)
    LK = pd.concat([o["leakage"] for o in out if "leakage" in o], ignore_index=True)
    rows = [dict(zip(("study", "model", "protocol", "against"), k)) | C.mean_ci(g["skill"])
            for k, g in SK.groupby(["study", "model", "protocol", "against"])]
    SS = pd.DataFrame(rows)
    for df, name in ((SK, "e11_skill"), (SS, "e11_skill_summary"), (AB, "e11_ablation"), (PI, "e11_permutation"),
                     (LK, "e11_leakage")):
        ctx.table(df, name)
    plot(ctx, SS, AB, PI, LK)

    ar1 = SS[SS.against == "ar1"].set_index(["study", "model", "protocol"])["mean"]
    skill = {s: {f"{m}/{p}": C.r4(ar1[(s, m, p)]) for m, p in MODEL_ORDER if (s, m, p) in ar1.index}
             for s in ("demo", "null")}
    drop = AB[AB.variant == "drop"].groupby(["study", "modality"])["skill"].mean()
    perm = PI.groupby(["study", "group"])["importance"].mean()
    lk = LK[LK.check == "skill vs AR(1): leaky model / oracle"]
    flagged = LK[LK.check == "disguised copy flagged by audit"]["result"].astype(str).eq("True")
    refused = LK[LK.check == "lag-0 feature"]["result"].eq("refused")
    return {"n_seeds": len(seeds), "subjects_x_sessions": list(size), "sequence_model_included": not ctx.quick,
            "skill_vs_person_ar1": skill,
            "best_learned_demo": max(((k, v) for k, v in skill["demo"].items() if not k.startswith("oracle")
                                      and v is not None), key=lambda kv: kv[1]),
            "ablation_drop": {s: {m: C.r4(v) for m, v in drop[s].items()} for s in ("demo", "null")},
            "permutation_importance": {s: {m: C.r4(v) for m, v in perm[s].items()} for s in ("demo", "null")},
            "leakage_lag0_refused": f"{int(refused.sum())}/{len(refused)}",
            "leakage_disguised_flagged": f"{int(flagged.sum())}/{len(flagged)}",
            "leaky_skill_vs_ar1": C.r4(lk["leaky_skill"].mean()), "oracle_skill_vs_ar1": C.r4(lk["oracle_skill"].mean())}


def plot(ctx, SS, AB, PI, LK) -> None:
    import matplotlib.pyplot as plt
    style.use()
    fig = plt.figure(figsize=(style.WIDTH, 5.4), layout="constrained")
    gs = fig.add_gridspec(2, 3, height_ratios=[1.35, 1])
    top = [fig.add_subplot(gs[0, 0])]
    top += [fig.add_subplot(gs[0, j], sharey=top[0]) for j in (1, 2)]
    present = [mp for mp in MODEL_ORDER if ((SS.model == mp[0]) & (SS.protocol == mp[1])).any()]
    y = np.arange(len(present))
    for ax, against, title in zip(top, ("ar1", "persistence", "person_mean"),
                                  ("vs person AR(1)", "vs persistence", "vs person mean")):
        for j, study in enumerate(("demo", "null")):
            q = SS[(SS.study == study) & (SS.against == against)].set_index(["model", "protocol"])
            m = np.array([q.loc[mp, "mean"] if mp in q.index else np.nan for mp in present])
            lo = np.array([q.loc[mp, "lo"] if mp in q.index else np.nan for mp in present])
            hi = np.array([q.loc[mp, "hi"] if mp in q.index else np.nan for mp in present])
            ok = np.isfinite(lo)
            yy = y + (j - 0.5) * 0.3
            ax.errorbar(m[ok], yy[ok], xerr=C.yerr(m[ok], lo[ok], hi[ok]), color=style.SERIES[j], marker="o", ms=3,
                        lw=0, elinewidth=1, mfc=style.SERIES[j] if study == "demo" else "white",
                        label=f"{study} study")
            ax.plot(m[~ok], yy[~ok], "o", color=style.SERIES[j], ms=3, mfc=style.SERIES[j] if study == "demo" else "white")
        ax.axvline(0, color=style.TRUTH, ls="--", lw=0.8)
        ax.axhspan(-0.5, 0.5, color=style.REFUSED, alpha=0.35, lw=0, zorder=0)
        ax.set_xlabel("skill = 1 - MSE / MSE(baseline)")
        ax.set_title(title)
    top[0].set_yticks(y, [f"{m.replace('_', ' ')} ({p})" for m, p in present], fontsize=5.8)
    top[0].invert_yaxis()
    for ax in top[1:]:
        plt.setp(ax.get_yticklabels(), visible=False)
    top[0].legend(loc="lower left", fontsize=5.5)
    top[0].text(0.02, 0.0, "planted ceiling", transform=top[0].get_yaxis_transform(), ha="left", va="center",
                fontsize=5.2, color=style.INK_SECONDARY)

    bottom = [fig.add_subplot(gs[1, j]) for j in range(3)]
    for ax, df, key, val, title, xl in ((bottom[0], AB[AB.variant == "drop"], "modality", "skill",
                                         "Modality ablation (drop one)", "skill it adds (full - without)"),
                                        (bottom[1], PI, "group", "importance", "Permutation importance",
                                         "skill lost when permuted")):
        cats = sorted(df[key].unique())
        yy = np.arange(len(cats))
        for j, study in enumerate(("demo", "null")):
            g = df[df.study == study].groupby(key)[val]
            m = g.mean().reindex(cats).to_numpy()
            sd = g.std().reindex(cats).fillna(0).to_numpy()
            ax.errorbar(m, yy + (j - 0.5) * 0.3, xerr=sd, color=style.SERIES[j], marker="o", ms=3, lw=0,
                        elinewidth=1, mfc=style.SERIES[j] if study == "demo" else "white", label=study)
        ax.axvline(0, color=style.INK_MUTED, lw=0.6)
        ax.set_yticks(yy, cats)
        ax.invert_yaxis()
        ax.set_xlabel(xl + " (mean ± SD, seeds)")
        ax.set_title(title)
    bottom[0].legend(loc="lower right", fontsize=5.5, ncol=2)

    ax = bottom[2]
    lk = LK[LK.check == "skill vs AR(1): leaky model / oracle"]
    x = np.arange(len(lk))
    ax.bar(x - 0.2, lk["oracle_skill"], width=0.38, color=style.SERIES[2], label="oracle (planted ceiling)")
    ax.bar(x + 0.2, lk["leaky_skill"], width=0.38, color=style.SERIES[7], label="model with disguised leak")
    flagged = LK[LK.check == "disguised copy flagged by audit"]["result"].astype(str).eq("True")
    refused = LK[LK.check == "lag-0 feature"]["result"].eq("refused")
    ax.text(0.02, 0.98, f"lag-0 copy refused: {int(refused.sum())}/{len(refused)}\n"
                        f"disguised copy flagged: {int(flagged.sum())}/{len(flagged)}", transform=ax.transAxes,
            va="top", fontsize=5.6, color=style.INK_SECONDARY)
    ax.set_xticks(x, [f"seed {s}" for s in lk["seed"]])
    ax.set_ylim(0, 1.5)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("skill vs person AR(1)")
    ax.set_title("Leakage")
    ax.legend(loc="upper right", fontsize=5.3, bbox_to_anchor=(1, 0.86))
    style.label_panels([*top, *bottom])
    ctx.figure(fig, NAME)


if __name__ == "__main__":
    C.main(__import__(__name__))
