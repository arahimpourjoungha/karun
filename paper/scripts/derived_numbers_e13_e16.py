"""Numbers quoted for E13-E16 that are not stored as such in paper/results/summary.json.

    python scripts/derived_numbers_e13_e16.py      # prints JSON, writes scripts/derived_numbers_e13_e16.json

Nothing is re-run: every value is a ratio, range, count or selection of numbers in
summary.json or in paper/results/e13_*.csv ... e16_*.csv of the package repository.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "paper" / "results"
OUT = Path(__file__).resolve().with_suffix(".json")


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(RES / f"{name}.csv", keep_default_na=False, na_values=["", "nan", "NaN"])


def r4(x) -> float:
    return round(float(x), 4)


def rng(s: pd.Series) -> list[float]:
    return [r4(s.min()), r4(s.max())]


def main() -> dict:
    S = json.loads((RES / "summary.json").read_text())
    out: dict = {}

    # ---------------- E13
    e13 = read("e13_summary")
    out["e13_reps_per_cell"] = int(e13["n"].iloc[0])
    null = e13[e13["scenario"] != "effect"]
    eff = e13[e13["scenario"] == "effect"]
    for a in ("coupling", "treatment"):
        q = null[null["analysis"] == a]
        iid_max = q[q["model"] == "iid"]["reject"].max()
        out[f"e13_{a}_iid_fpr_max"] = r4(iid_max)
        out[f"e13_{a}_iid_fpr_max_over_nominal"] = round(float(iid_max) / 0.05, 1)
        out[f"e13_{a}_car1_fpr_range"] = rng(q[q["model"] == "car1"]["reject"])
        out[f"e13_{a}_ar1_fpr_range"] = rng(q[q["model"] == "ar1"]["reject"])
        out[f"e13_{a}_car1_null_coverage_range"] = rng(q[q["model"] == "car1"]["coverage"])
        qe = eff[eff["analysis"] == a]
        out[f"e13_{a}_car1_effect_coverage_range"] = rng(qe[qe["model"] == "car1"]["coverage"])
        out[f"e13_{a}_iid_se_ratio_rho0.8_null"] = r4(q[(q["model"] == "iid") & (q["rho"] == 0.8)]["se_ratio"].iloc[0])
    # car1 cells whose Wilson interval of the FPR excludes 0.05
    c1 = null[null["model"] == "car1"]
    out["e13_car1_null_cells"] = int(len(c1))
    out["e13_car1_cells_wilson_excludes_0.05"] = int(((c1["reject_lo"] > 0.05) | (c1["reject_hi"] < 0.05)).sum())
    out["e13_car1_rho_hat_abs_bias_max"] = r4((e13[e13["model"] == "car1"]["rho_hat"] - e13[e13["model"] == "car1"]["rho"]).abs().max())
    out["e13_ar1_rho_hat_range_at_0.8"] = rng(e13[(e13["model"] == "ar1") & (e13["rho"] == 0.8)]["rho_hat"])

    # ---------------- E14
    e14 = read("e14_summary")
    out["e14_reps_per_cell"] = int(e14["n_rep"].iloc[0])
    pl = e14[(e14["scenario"] == "planted") & (e14["fit"] == "mels")]
    out["e14_a_T_mean_range_all_cells"] = rng(pl["a_T_mean"])
    out["e14_a_T_coverage_range_all_cells"] = rng(pl["a_T_coverage"])
    nl = e14[e14["scenario"].eq("null") & (e14["fit"] == "mels") & (e14["n_subjects"] >= 8)]
    out["e14_null_cells_G>=8"] = int(len(nl))
    out["e14_null_a_T_fpr_range_G>=8"] = rng(nl["a_T_reject"])
    out["e14_null_b_T_fpr_range_G>=8"] = rng(nl["b_T_reject"])
    out["e14_null_a_x_fpr_range_G>=8"] = rng(nl["a_x_reject"])
    out["e14_null_a_x_cells_wilson_above_0.05_G>=8"] = int((nl["a_x_reject_lo"] > 0.05).sum())
    out["e14_null_a_x_cells_wilson_above_0.05_detail"] = [
        f"G={int(r.n_subjects)},S={int(r.n_sessions)}: {r4(r.a_x_reject)} ({r4(r.a_x_reject_lo)}-{r4(r.a_x_reject_hi)})"
        for r in nl[nl["a_x_reject_lo"] > 0.05].itertuples()]
    out["e14_null_a_x_normal_ref_range_G>=8"] = rng(nl["a_x_reject_normal"])
    n3 = e14[e14["scenario"].eq("null") & (e14["fit"] == "mels") & (e14["n_subjects"] == 3)]
    out["e14_null_a_x_normal_ref_G3_range"] = rng(n3["a_x_reject_normal"])
    pp3 = e14[e14["scenario"].eq("null") & (e14["fit"] == "per_person")]
    out["e14_null_per_person_fallback_G3_fpr_range"] = rng(pp3["a_T_reject"])
    out["e14_sd_ratio_planted"] = S["e14_location_scale"]["planted_sd_ratio"]
    out["e14_mels_sd_ratio_range"] = rng(pd.Series(S["e14_location_scale"]["mels_sd_ratio_by_people_S30"]))
    het = S["e14_location_scale"]
    out["e14_heterogeneous_mels_fpr"] = het["heterogeneous_fpr_mels_by_people"]
    out["e14_heterogeneous_two_stage_fpr"] = het["heterogeneous_fpr_two_stage_by_people"]
    h20 = e14[(e14["scenario"] == "heterogeneous") & (e14["n_subjects"] == 20)].iloc[0]
    out["e14_heterogeneous_G20_mels_fpr_wilson"] = [r4(h20["a_T_reject_lo"]), r4(h20["a_T_reject_hi"])]
    p8 = e14[(e14["scenario"] == "planted") & (e14["fit"] == "mels") & (e14["n_subjects"] == 8)]
    out["e14_planted_G8_a_x_power_range"] = rng(p8["a_x_reject"])
    pp = read("e14_person_fits")
    out["e14_person_fits_rows"] = int(len(pp))

    # ---------------- E15
    its = read("e15_its_summary")
    n = its[its["scenario"] != "effect"]
    out["e15_its_reps_per_cell"] = int(its["reps"].iloc[0])
    for m in ("ols", "hac", "ar1"):
        for term in ("level_change", "slope_change"):
            q = n[(n["se_method"] == m) & (n["term"] == term)]
            out[f"e15_{m}_{term}_fpr_range"] = rng(q["reject"])
            out[f"e15_{m}_{term}_null_coverage_range"] = rng(q["coverage"])
    hac0 = n[(n["se_method"] == "hac") & (n["rho"] == 0)]
    out["e15_hac_fpr_range_rho0"] = rng(hac0["reject"])
    hac_se = n[(n["se_method"] == "hac")]
    out["e15_hac_mean_se_over_sd_range"] = rng(hac_se["mean_se"] / hac_se["sd_estimate"])
    ar_low = n[(n["se_method"] == "ar1") & (n["rho"] <= 0.3)]
    out["e15_ar1_fpr_range_rho<=0.3"] = rng(ar_low["reject"])
    e = its[its["scenario"] == "effect"]
    ae = e[e["se_method"] == "ar1"]
    out["e15_ar1_level_bias_abs_max"] = r4(ae[ae["term"] == "level_change"]["bias"].abs().max())
    out["e15_ar1_slope_bias_abs_max"] = r4(ae[ae["term"] == "slope_change"]["bias"].abs().max())
    out["e15_ar1_effect_coverage_range"] = rng(ae["coverage"])
    out["e15_ar1_level_power_range"] = rng(ae[ae["term"] == "level_change"]["reject"])
    out["e15_ar1_slope_power_range"] = rng(ae[ae["term"] == "slope_change"]["reject"])
    ml = read("e15_its_multilevel")
    out["e15_multilevel_reps"] = int(ml.groupby(["residual", "term"]).size().iloc[0])
    tr = read("e15_effect_translation")
    bc = tr[tr["kind"] == "bootstrap_coverage"]
    out["e15_auc_bootstrap_reps"] = int(bc["reps"].iloc[0])
    out["e15_auc_bootstrap_coverage_range"] = rng(bc["covered"])
    ln = tr[(tr["kind"] == "translation") & (tr["distribution"] == "lognormal")]
    worst = ln.loc[(ln["auc_mw"] - ln["auc_formula"]).abs().idxmax()]
    out["e15_lognormal_worst"] = dict(d=r4(worst["d"]), auc_mw=r4(worst["auc_mw"]), auc_formula=r4(worst["auc_formula"]))
    mn = read("e15_mnar_diagnostic")
    out["e15_mnar_reps_per_level"] = int(mn.groupby("mnar").size().iloc[0])
    tp = read("e15_tipping")
    out["e15_tipping_persons"] = int(len(tp))
    out["e15_tipping_seeds"] = int(tp["seed"].nunique())
    out["e15_oracle_delta_over_sigma_mean"] = r4((tp["oracle_delta"] / tp["sigma"]).mean())
    out["e15_tipping_missing_per_person_median"] = r4(tp["n_missing"].median())

    # ---------------- E16
    e16 = S["e16_design_planner"]
    st = read("e16_staggered")
    out["e16_staggered_reps"] = int(st["n_rep"].iloc[0])
    out["e16_staggered_fpr_range"] = rng(st["fpr"])
    out["e16_staggered_coverage_range"] = rng(st["coverage"])
    out["e16_staggered_cells_within_2mcse"] = int(round(e16["d_power_vs_analytic"]["staggered_period"]["share_within_2_mcse"] * 12))
    bs = read("e16_blocked_vs_staggered")
    out["e16_blocked_reps"] = int(bs["n_rep"].iloc[0])
    for sched in ("blocked", "staggered"):
        for est in ("order_adjusted", "phase_linear", "phase_period", "prepost"):
            q = bs[(bs["schedule"] == sched) & (bs["analysis"] == est)]
            if q["bias"].notna().any():
                out[f"e16_{sched}_{est}_bias_range"] = rng(q["bias"])
                out[f"e16_{sched}_{est}_fpr_range"] = rng(q["fpr"])
                out[f"e16_{sched}_{est}_coverage_range"] = rng(q["coverage"])
    out["e16_blocked_linear_warning_rate"] = rng(bs[(bs["schedule"] == "blocked") & (bs["analysis"] == "phase_linear")]["warning_rate"])
    cp = read("e16_coupling")
    out["e16_coupling_reps"] = int(cp["n_rep"].iloc[0])
    small, large = cp[cp["n_subjects"] <= 10], cp[cp["n_subjects"] >= 20]
    out["e16_coupling_analytic_minus_sim_N<=10_mean"] = r4((small["power_analytic"] - small["power"]).mean())
    out["e16_coupling_analytic_minus_sim_N<=10_max"] = r4((small["power_analytic"] - small["power"]).max())
    out["e16_coupling_analytic_minus_sim_N>=20_mean"] = r4((large["power_analytic"] - large["power"]).mean())
    out["e16_coupling_fpr_range_N<=10"] = rng(small["fpr"])
    out["e16_coupling_coverage_range_N<=10"] = rng(small["coverage"])
    out["e16_coupling_mean_se_over_emp_se_N5"] = rng(cp[cp["n_subjects"] == 5]["mean_se"] / cp[cp["n_subjects"] == 5]["emp_se"])
    out["e16_coupling_cells_within_2mcse"] = int(round(e16["d_power_vs_analytic"]["coupling"]["share_within_2_mcse"] * 12))
    gr = read("e16_grant")
    out["e16_grant_grid_cells"] = 14 * 7  # n_subjects 20..150 by 10 (14) x n_sessions 10..40 by 5 (7), script line 125
    out["e16_grant_cells_simulated"] = int(len(gr))
    out["e16_grant_feasible_cells"] = int(gr["feasible"].astype(str).str.lower().eq("true").sum())
    an = read("e16_analytic")
    out["e16_gtheory_reps"] = int(an["n_rep"].iloc[0])

    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main()
