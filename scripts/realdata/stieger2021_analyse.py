"""Analyse the per-session Studies written by stieger2021_process.py.

    python stieger2021_analyse.py --dir <folder with sessions/> --out <results folder>
"""
from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from karun import coupling, design, longitudinal
from karun.core import Study

MAPS = ("alpha_log_abs", "wpli_alpha", "imcoh_alpha", "coh_alpha", "plv_alpha")
SCALARS = ("behaviour:bci_accuracy", "eeg:alpha_abs", "eeg:alpha_rel", "eeg:paf", "eeg:aperiodic_exponent")


def merge(folder: Path) -> tuple[Study, pd.DataFrame]:
    sessions, features, maps, persons, infos = [], [], {}, {}, []
    for p in sorted((folder / "sessions").glob("S*.pkl")):
        d = pd.read_pickle(p)
        st = d["study"]
        sessions.append(st.sessions)
        features.append(st.features)
        for k, v in st.maps.items():
            maps.setdefault(k, []).extend(v)
        persons[d["person"]["subject"]] = d["person"]
        infos.append(d["info"])
    people = pd.DataFrame(list(persons.values()))
    people["group"] = people["arm"]           # karun reads arms from participants["group"]
    out = Study(participants=people, sessions=pd.concat(sessions, ignore_index=True))
    out.add_features(pd.concat(features, ignore_index=True))
    for (mod, task, name), lst in maps.items():
        out.add_maps(mod, task, name, lst)
    return out, pd.DataFrame(infos)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gtheory-elements", type=int, default=60)
    ap.add_argument("--n-perm", type=int, default=2000)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    warnings.simplefilter("ignore")
    st, info = merge(a.dir)
    pd.to_pickle(st, a.out / "study.pkl")
    info.to_csv(a.out / "sessions_info.csv", index=False)
    per = st.sessions.groupby("subject").size()
    arms = st.participants.set_index("subject")["arm"]
    pd.Series({"sessions": len(st.sessions), "people": st.sessions.subject.nunique(),
               "MBSR": int((arms == "MBSR").sum()), "control": int((arms == "control").sum()),
               "sessions per person (median)": float(per.median()), "sessions per person (min)": int(per.min()),
               "sessions per person (max)": int(per.max()),
               "people with 8+ sessions": int((per >= 8).sum()),
               "clean fraction (median)": float(info.clean_fraction.median()),
               "bad channels (median)": float(info.n_bad_channels.median()),
               "trials flagged by dataset (median)": float(info.n_artifact_trials.median())}).to_csv(a.out / "flow.csv")
    design.available(st).to_csv(a.out / "gate.csv", index=False)
    print("merged", len(st.sessions), "sessions", flush=True)

    rows = []
    for m in MAPS:
        t0 = time.time()
        src = ("eeg", "bci", m)
        g = longitudinal.gtheory(st, src, max_elements=a.gtheory_elements, rng=0)
        g.components.to_csv(a.out / f"gtheory_components_{m}.csv", index=False)
        fp = longitudinal.fingerprint(st, src, common_only=False, n_perm=a.n_perm, rng=0)
        rows.append({"map": m, "Rc_single": g.Rc_single, "R1F_single": g.R1F_single, "Rc_pooled": g.Rc,
                     "R1F_pooled": g.R1F, "n_people": g.n_subjects, "n_sessions": g.n_sessions,
                     "fp_accuracy": float(fp.id_accuracy), "fp_chance": float(np.mean(fp.chance)),
                     "fp_p": float(fp.pval)})
        pd.DataFrame(rows).to_csv(a.out / "reliability_fingerprint.csv", index=False)
        print(m, f"{time.time() - t0:.0f} s", flush=True)

    icc = []
    for s in SCALARS:
        mod, meas = s.split(":")
        f = st.features[(st.features.modality == mod) & (st.features.measure == meas)].dropna(subset=["value"])
        icc.append(longitudinal.icc_curve(st, s, common_only=False, rng=0)
                   .assign(measure=s, n_sessions=len(f), n_people=int((f.groupby("subject").session.nunique() >= 2).sum())))
    pd.concat(icc).to_csv(a.out / "icc_curves.csv", index=False)

    growth, arms_out = [], []
    for s in ("behaviour:bci_accuracy", "eeg:alpha_abs"):
        for res, tm in (("iid", "start"), ("car1", "start"), ("iid", "order"), ("car1", "order")):
            g = longitudinal.growth_curve(st, s, by_arm=True, time=tm, residual=res)
            r = g.table.iloc[0]
            u = 7.0 if tm == "start" else 1.0          # per week on elapsed days, per session on order
            growth.append({"measure": s, "residual": res, "time": tm, "slope_ref": r.slope * u,
                           "se": r.slope_se * u, "p": r.slope_p, "rho": r.get("rho", np.nan), "note": g.note})
            if len(g.arms):
                A = g.arms.assign(measure=s, residual=res, time=tm)
                A["slope_difference"] *= u
                A["se"] *= u
                arms_out.append(A)
    pd.DataFrame(growth).to_csv(a.out / "growth.csv", index=False)
    if arms_out:
        pd.concat(arms_out).to_csv(a.out / "growth_by_arm.csv", index=False)

    from karun import intervention
    try:
        its = intervention.interrupted_time_series(st, baseline="pre", treatment="post",
                                                   measures=["bci_accuracy"])
        msg = f"fitted {len(its)} rows"
    except ValueError as e:
        msg = str(e)
    (a.out / "its.txt").write_text(msg + "\n")
    ch = longitudinal.change_detection(st, "behaviour:bci_accuracy", rng=0)
    ch.to_csv(a.out / "change_detection.csv", index=False)

    cp = []
    for res, tm in (("iid", "order"), ("car1", "start")):
        c = coupling.coupling(st, ["behaviour:bci_accuracy"], ["eeg:alpha_abs", "eeg:alpha_rel", "eeg:paf"],
                              covariates=("order",), residual=res, time=tm).table.assign(residual=res)
        for col in ("p_within", "p_between"):
            ok = c[col].notna()
            c.loc[ok, col.replace("p_", "q_")] = multipletests(c.loc[ok, col], method="fdr_bh")[1]
        cp.append(c)
    pd.concat(cp).to_csv(a.out / "coupling.csv", index=False)
    print("done", flush=True)


if __name__ == "__main__":
    main()
