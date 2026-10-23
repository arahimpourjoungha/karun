"""Numbers quoted in the manuscript that are not in paper/results/summary.json, computed from the result tables.

    python paper/scripts/derived_numbers.py      # prints JSON and writes paper/scripts/derived_numbers.json

Nothing here re-runs an experiment; every value is a count, mean or selection
of rows in paper/results/*.csv.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

RES = Path(__file__).resolve().parents[1] / "results"


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(RES / f"{name}.csv", keep_default_na=False, na_values=["", "nan", "NaN"])


def r4(x) -> float:
    return round(float(x), 4)


def main() -> dict:
    out: dict = {}

    # E1: replicates per cell of the fingerprint-null grid
    fp = read("e01_fingerprint_null")
    out["e01_reps_per_cell"] = int(fp["n_rep"].iloc[0])
    out["e01_null_fpr_range"] = [r4(fp["fpr"].min()), r4(fp["fpr"].max())]

    # E2: number of simulated studies per panel
    out["e02_n_dissociation_per_measure"] = int(read("e02_dissociation").groupby("measure").size().iloc[0])
    out["e02_n_recovery_studies"] = int(len(read("e02_recovery")))
    pl = read("e02_planner")
    out["e02_planner_people"] = int(len(pl))
    pc = read("e02_precision")
    sess = pc[pc["factor"] == "sessions"]
    out["e02_Rc_single_mean_by_sessions"] = {str(int(k)): r4(v) for k, v in sess.groupby("value")["Rc_single"].mean().items()}
    out["e02_Rc_single_planted"] = r4(sess["Rc_single_planted"].iloc[0])
    out["e02_R1F_single_planted"] = r4(sess["R1F_single_planted"].iloc[0])

    # E3: power at the largest step and drift
    rt = read("e03_rates")
    for scen, size in (("step", 1.5), ("drift", 0.5)):
        q = rt[(rt["scenario"] == scen) & (rt["size"] == size)]
        out[f"e03_{scen}_{size}_detect"] = {str(int(n)): r4(d) for n, d in zip(q["n_sessions"], q["detect"])}
        out[f"e03_{scen}_{size}_classified"] = {str(int(n)): r4(d) for n, d in zip(q["n_sessions"], q["correct"])}
    out["e03_people_per_cell"] = int(rt["n_people"].iloc[0])

    # E4: replicates per people count
    s4 = read("e04_summary")
    out["e04_reps_per_size"] = int(s4["n_rep"].iloc[0])
    cov = s4[s4["fit"] == "default"].set_index("n_subjects")[["coverage", "coverage_lo", "coverage_hi"]]
    out["e04_coverage_ci_16_32"] = {str(int(k)): [r4(a), r4(b), r4(c)] for k, (a, b, c) in cov.loc[[16, 24, 32]].iterrows()}

    # E5: replicates
    out["e05_n_fallacy"] = int(len(read("e05_fallacy")))
    out["e05_n_fpr_per_tau"] = int(read("e05_fpr").groupby("tau").size().iloc[0])
    out["e05_n_lagged_studies"] = int(read("e05_lagged")["seed"].nunique())
    out["e05_n_phase_per_scenario"] = int(read("e05_phase").groupby("scenario").size().iloc[0])

    # E6: replicate counts and power of the staggered period model at effect 0.5
    cs = read("e06_confound_summary")
    p = cs[(cs["design"] == "staggered") & (cs["effect"] == 0.5) & (cs["estimator"] == "multilevel_period")]
    out["e06_period_power_effect_0.5"] = {d: r4(v) for d, v in zip(p["drift"], p["reject"])}
    conf = read("e06_confound")
    out["e06_n_studies_per_cell"] = int(conf.groupby(["design", "drift", "effect"])["seed"].nunique().iloc[0])
    early = read("e06_early")
    out["e06_early_n_pseudo_median"] = r4(early["n_pseudo"].median())
    out["e06_early_n_people_per_scenario"] = {s: int(n) for s, n in early.groupby("scenario").size().items()}

    # E7: replicates
    var = read("e07_var")
    out["e07_var_reps_per_T"] = int(var.groupby("T").size().iloc[0])
    out["e07_mlvar_reps_per_size"] = int(read("e07_mlvar").groupby("n_persons").size().iloc[0])

    # E8: seeds
    out["e08_catalogue_seeds"] = int(read("e08_catalogue")["seed"].nunique())
    out["e08_fingerprint_seeds"] = int(read("e08_fingerprint")["seed"].nunique())

    # E9: seeds and sessions
    rules = read("e09_rules")
    out["e09_seeds"] = int(rules["seed"].nunique())

    # E11: CI of oracle and best learned model skill vs AR(1), demo
    sk = read("e11_skill_summary")
    sel = sk[(sk["study"] == "demo") & (sk["against"] == "ar1")]
    for model, prot in (("oracle", "within"), ("pooled_ridge_daily", "hybrid"), ("pooled_ridge", "hybrid")):
        row = sel[(sel["model"] == model) & (sel["protocol"] == prot)].iloc[0]
        out[f"e11_demo_{model}_{prot}_vs_ar1"] = [r4(row["mean"]), r4(row["lo"]), r4(row["hi"])]
    pers = sk[(sk["study"] == "demo") & (sk["against"] == "persistence") & (sk["model"] == "oracle")].iloc[0]
    out["e11_demo_oracle_vs_persistence"] = [r4(pers["mean"]), r4(pers["lo"]), r4(pers["hi"])]
    pm = sk[(sk["study"] == "demo") & (sk["against"] == "person_mean") & (sk["model"] == "oracle")].iloc[0]
    out["e11_demo_oracle_vs_person_mean"] = [r4(pm["mean"]), r4(pm["lo"]), r4(pm["hi"])]
    perm = read("e11_permutation")
    q = perm[perm["study"] == "demo"].groupby("group")["q"].apply(lambda s: int((s < 0.05).sum()))
    out["e11_demo_perm_seeds_q_lt_0.05"] = {k: int(v) for k, v in q.items()}
    qn = perm[perm["study"] == "null"].groupby("group")["q"].apply(lambda s: int((s < 0.05).sum()))
    out["e11_null_perm_seeds_q_lt_0.05"] = {k: int(v) for k, v in qn.items()}
    return out


if __name__ == "__main__":
    res = main()
    text = json.dumps(res, indent=2)
    print(text)
    (Path(__file__).resolve().parent / "derived_numbers.json").write_text(text + "\n")
