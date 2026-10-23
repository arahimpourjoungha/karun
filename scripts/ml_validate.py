"""Validate the multimodal forecasting layer against planted truth.

For a demo study (VAR dynamics, cross-lags, wristband couplings, treatment)
and a null study (only each state's own autoregression), over several seeds:

* skill of every model x protocol against persistence, person mean and AR(1),
  next to the oracle ceiling computed from the true latent VAR;
* refit-based modality ablation and within-person permutation importance;
* the leakage refusal and the leakage screen.

Usage::

    python scripts/ml_validate.py --seeds 0 1 2 --subjects 16 --sessions 30 [--net]

Prints tables and writes them as CSV to ``--out`` (default ``ml_validation``).
"""
from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from precisionwear.ml import (IdiographicLinear, LeakageError, LeakageWarning, PooledBoosting, PooledLinear,
                              SequenceModel, audit_leakage, benchmark, daily_panel, make_dataset,
                              modality_ablation, oracle_dataset, permutation_importance, evaluate)
from precisionwear.simulate import demo_study, null_study

TARGETS = {"mood": ("ema:mood", {"ema:happy": 1, "ema:sad": -1}),
           "stress": ("ema:stress", {"ema:stressed": 1, "ema:relaxed": -1})}


DAILY = ("history", "ema", "wristband", "design")


def models(ds, with_net: bool) -> dict:
    mods = tuple(m for m in ds.modalities if m != "oracle")
    out = {"oracle": IdiographicLinear(modalities=("oracle",)),
           "idio_history": IdiographicLinear(modalities=("history",)),
           "idio_enet": IdiographicLinear(modalities=mods, max_lag=1, method="enet"),
           "pooled_ridge": PooledLinear(modalities=mods),
           "pooled_ridge_daily": PooledLinear(modalities=DAILY),
           "pooled_gbm": PooledBoosting(modalities=mods)}
    if with_net:
        out["net"] = SequenceModel()
        out["net_daily"] = SequenceModel(modalities=DAILY)
    return out


def run(kind: str, seed: int, n_subjects: int, n_sessions: int, state: str, with_net: bool) -> dict:
    sim = (demo_study if kind == "demo" else null_study)(seed=seed, n_subjects=n_subjects, n_sessions=n_sessions,
                                                          minute_coverage="all")
    col, weights = TARGETS[state]
    panel = daily_panel(sim.study).composite(col, weights)
    ds = oracle_dataset(make_dataset(panel, col, lags=2), sim.truth, [state])
    ms = models(ds, with_net)
    idio = {k: m for k, m in ms.items() if m.idiographic}
    pooled = {k: m for k, m in ms.items() if not m.idiographic}
    tab = pd.concat([benchmark(ds, idio, ("within",))[0], benchmark(ds, pooled, ("loso", "hybrid"))[0]],
                    ignore_index=True)
    abl = modality_ablation(ds, PooledLinear(), "hybrid")
    ev = evaluate(ds.drop_modalities(["oracle"]), PooledLinear(), "hybrid")
    perm = permutation_importance(ev, ds.drop_modalities(["oracle"]), n_repeats=3, seed=seed)
    for t in (tab, abl, perm):
        t.insert(0, "seed", seed)
        t.insert(0, "study", kind)
    return {"skill": tab, "ablation": abl, "permutation": perm, "ds": ds}


def leakage_demo(ds) -> pd.DataFrame:
    """A same-day copy of the target is refused; a disguised one is flagged and beats the oracle."""
    rows = []
    try:
        ds.add_feature("ema:same_day_target[lag0]", ds.y, modality="ema", lag=0)
        rows.append({"check": "lag-0 feature", "result": "accepted (FAILURE)"})
    except LeakageError:
        rows.append({"check": "lag-0 feature", "result": "refused"})
    noisy = ds.y + 0.3 * np.random.default_rng(0).standard_normal(len(ds))
    leaky = ds.add_feature("wristband:disguised[lag1]", noisy, modality="wristband", lag=1, kind="within")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        audit = audit_leakage(leaky)
    flagged = bool(audit.loc[audit.feature == "wristband:disguised[lag1]", "flagged"].iloc[0])
    rows.append({"check": "disguised copy flagged by audit", "result": str(flagged),
                 "warned": any(issubclass(x.category, LeakageWarning) for x in w)})
    s_leak = evaluate(leaky, PooledLinear(modalities=("history", "wristband")), "hybrid").summary()
    s_orc = evaluate(ds, IdiographicLinear(modalities=("oracle",)), "within").summary()
    leak_skill = float(s_leak.set_index("against").loc["ar1", "skill"])
    oracle_skill = float(s_orc.set_index("against").loc["ar1", "skill"])
    rows.append({"check": "skill vs AR(1): leaky model / oracle", "result": f"{leak_skill:.3f} / {oracle_skill:.3f}",
                 "leaky_skill": leak_skill, "oracle_skill": oracle_skill})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--subjects", type=int, default=16)
    ap.add_argument("--sessions", type=int, default=30)
    ap.add_argument("--state", choices=sorted(TARGETS), default="mood")
    ap.add_argument("--net", action="store_true", help="include the PyTorch sequence model (slower)")
    ap.add_argument("--out", default="ml_validation")
    a = ap.parse_args()
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"skill": [], "ablation": [], "permutation": []}
    last_ds = None
    for kind in ("demo", "null"):
        for seed in a.seeds:
            t = time.time()
            r = run(kind, seed, a.subjects, a.sessions, a.state, a.net)
            for k in res:
                res[k].append(r[k])
            last_ds = r["ds"] if kind == "demo" else last_ds
            print(f"{kind} seed {seed}: {time.time() - t:.0f} s")
    skill = pd.concat(res["skill"], ignore_index=True)
    agg = (skill.groupby(["study", "model", "protocol", "against"])["skill"]
           .agg(mean="mean", sd="std", n="size").reset_index())
    print("\nSkill (mean over seeds of the across-subject mean; sd across seeds)")
    print(agg.pivot_table(index=["study", "model", "protocol"], columns="against", values="mean").round(3))
    abl = pd.concat(res["ablation"], ignore_index=True)
    print("\nModality ablation (pooled ridge, hybrid): mean skill and number of seeds with q < 0.05")
    print(abl.groupby(["study", "variant", "modality"]).agg(skill=("skill", "mean"),
                                                            sig=("q", lambda q: int((q < 0.05).sum()))).round(3))
    perm = pd.concat(res["permutation"], ignore_index=True)
    print("\nPermutation importance (pooled ridge, hybrid)")
    print(perm.groupby(["study", "group"]).agg(importance=("importance", "mean"),
                                               sig=("q", lambda q: int((q < 0.05).sum()))).round(3))
    leak = leakage_demo(last_ds)
    print("\nLeakage checks")
    print(leak.to_string(index=False))
    skill.to_csv(out / "skill.csv", index=False)
    agg.to_csv(out / "skill_summary.csv", index=False)
    abl.to_csv(out / "ablation.csv", index=False)
    perm.to_csv(out / "permutation.csv", index=False)
    leak.to_csv(out / "leakage.csv", index=False)


if __name__ == "__main__":
    main()
