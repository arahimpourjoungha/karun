"""karun on repeated wearable fNIRS recordings: the InterGenSynchrony dataset (Moffat & Cross, 2026).

122 adults recorded in pairs once a week for six weeks with a wireless fNIRS cap (Cortivision Photon
Cap, 22 long channels over left and right inferior frontal gyrus and temporo-parietal junction, 4
short-separation channels) while drawing alone and together; after each visit each person rated their
closeness to their partner (1-7). Data: OpenNeuro ds008192, doi:10.18112/openneuro.ds008192.v1.0.5 (CC0).
The script needs only the BIDS fNIRS files (``sub-*/ses-*/nirs``) and
``sourcedata/hyperscanning/selfreport/sub-all_ses-all_post-selfreport-raw.csv``, about 2.8 GB; the
drawings and motion-capture folders of the release are not needed.

    python scripts/realdata/intergensynchrony.py --bids <ds008192 folder> --out <folder>

Each weekly visit is one session. Recordings are read with ``wnirs.io.read_snirf`` (``pip install
"wnirs[snirf]"``) and processed three ways:

* ``main``: short-separation regression (the mean of the four short channels), task GLM (every
  drawing block against baseline), prewhitened Pearson connectivity;
* ``nossr``: no short-separation regression, Pearson connectivity (scalp signal left in);
* ``partial``: no regression beforehand, partial-correlation connectivity conditioned on the short
  channels (Lanka et al., 2022).

Written to ``--out``: ``log_<variant>.csv`` (per recording), ``flow.csv``, ``gate.csv``,
``reliability_fingerprint.csv`` (R_c and R_1F, single element and pooled, and fingerprinting, per
map and variant), ``gtheory_components_<variant>_<map>.csv``, ``icc_curves.csv`` (four regions and
closeness), ``growth_closeness.csv`` (independent, AR(1) and CAR(1) residuals),
``coupling_closeness.csv`` (independent and CAR(1) residuals) and ``dyad_sensitivity.csv`` (people
nested in pairs). The G-theory fits of the connectivity maps are slow (minutes to hours); they use a
random sample of ``--gtheory-elements`` connections.
"""
from __future__ import annotations

import argparse
import glob
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from wnirs.io import read_snirf

from karun import coupling, design, fnirs, longitudinal

#: Stimulus groups of the drawing task (stored as "1" or "1.0" depending on the file).
NAMES = {**{str(k): v for k, v in enumerate(("alone", "codraw1", "codraw2", "collab"), 1)},
         **{f"{k}.0": v for k, v in enumerate(("alone", "codraw1", "codraw2", "collab"), 1)}}
#: Block lengths in seconds; the collaborative task varied from 0.5 to 6 minutes and is modelled as 2.
DURATIONS = {"alone": 300.0, "codraw1": 300.0, "codraw2": 300.0, "collab": 120.0}
#: Montage patches: sources 1-3 over left IFG, 4-6 left TPJ, 7-9 right IFG, 10-12 right TPJ (nearest
#: region centre in the dataset's digitised channel-to-region distances); sources 13-16 are short.
PATCH = {**{s: ("IFG", "L") for s in (1, 2, 3)}, **{s: ("TPJ", "L") for s in (4, 5, 6)},
         **{s: ("IFG", "R") for s in (7, 8, 9)}, **{s: ("TPJ", "R") for s in (10, 11, 12)}}
REGIONS = ("L_IFG", "R_IFG", "L_TPJ", "R_TPJ")
VARIANTS = {
    "main": dict(pre=dict(dark="none", ssr="mean", sd_distance=23.0), conn=dict(method="pearson")),
    "nossr": dict(pre=dict(dark="none", ssr="none", sd_distance=23.0), conn=dict(method="pearson")),
    "partial": dict(pre=dict(dark="none", ssr="none", sd_distance=23.0), conn=dict(method="partial")),
}
CONN = ("fnirs", "drawing", "hbo_z/connectivity")
TASK = ("fnirs", "drawing", "hbo_beta/task")


def reader(path, **_):
    return read_snirf(path, condition_names=NAMES, durations=DURATIONS)


def regions(layout: pd.DataFrame) -> pd.DataFrame:
    reg = [PATCH.get(int(s), (np.nan, np.nan)) if t == 1 else (np.nan, np.nan) for s, t in zip(layout.S, layout.Type)]
    return pd.DataFrame({"index": np.arange(len(layout)), "S": layout.S.to_numpy(), "D": layout.D.to_numpy(),
                         "Region": [r[0] for r in reg], "Hemisphere": [r[1] for r in reg],
                         "RegionName": [r[0] for r in reg]})


def process(files, variant):
    cfg = VARIANTS[variant]
    pr = fnirs.process_recordings(files, reader=reader, preprocess_options=cfg["pre"], contrasts=["task"],
                                  connectivity=("HbO",), connectivity_options=cfg["conn"],
                                  regions=regions(reader(files[0]).layout))
    st = pr.study
    # six sessions hold two recordings of the same visit: one value per session
    st.features = st.features.groupby(["subject", "session", "task", "modality", "measure"], as_index=False)["value"].mean()
    st.sessions = st.sessions.sort_values("start").drop_duplicates(["subject", "session", "task"])
    return st, pr.log


def closeness(bids: Path, st) -> pd.DataFrame:
    post = pd.read_csv(bids / "sourcedata/hyperscanning/selfreport/sub-all_ses-all_post-selfreport-raw.csv")
    cl = pd.DataFrame({"subject": post.pID.astype(str), "session": post.visit.map(lambda x: f"{x:02d}"),
                       "task": "drawing", "modality": "ema", "measure": "closeness",
                       "value": post.self_others.astype(float), "dyad": post.dyadID.astype(str)})
    have = set(map(tuple, st.sessions[["subject", "session"]].astype(str).to_numpy()))
    return cl[[(s, v) in have for s, v in zip(cl.subject, cl.session)]]


def bh(t: pd.DataFrame, cols=("p_within", "p_between")) -> pd.DataFrame:
    for c in cols:
        ok = t[c].notna()
        t.loc[ok, c.replace("p_", "q_")] = multipletests(t.loc[ok, c], method="fdr_bh")[1]
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bids", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--subjects", type=int, default=None, help="first N people only (a quick check)")
    ap.add_argument("--gtheory-elements", type=int, default=60)
    ap.add_argument("--n-perm", type=int, default=2000)
    ap.add_argument("--cache", action="store_true", help="keep the processed studies and reuse them on a rerun")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    warnings.simplefilter("ignore")
    files = sorted(glob.glob(str(a.bids / "sub-*/ses-*/nirs/*_nirs.snirf")))
    if a.subjects:
        keep = sorted({Path(f).name.split("_")[0] for f in files})[:a.subjects]
        files = [f for f in files if Path(f).name.split("_")[0] in keep]

    studies, rows = {}, []
    for v in VARIANTS:
        t0 = time.time()
        cache = a.out / f"study_{v}.pkl"
        if a.cache and cache.exists():
            st, log = pd.read_pickle(cache), pd.read_csv(a.out / f"log_{v}.csv")
        else:
            st, log = process(files, v)
            log.to_csv(a.out / f"log_{v}.csv", index=False)
            if a.cache:
                pd.to_pickle(st, cache)
        studies[v] = st
        print(f"{v}: {len(log)} recordings, {log.status.value_counts().to_dict()}, {time.time() - t0:.0f} s", flush=True)

    st = studies["main"]
    cl = closeness(a.bids, st)
    st.add_features(cl.drop(columns="dyad"))
    log = pd.read_csv(a.out / "log_main.csv")
    pd.Series({"recordings": len(log), "people": log.subject.nunique(),
               "sessions per person (median)": float(st.sessions.groupby("subject").size().median()),
               "median usable long channels": float(log.n_usable.median()),
               "long channels": int(log.n_long.max()),
               "recordings with < half usable": int((log.n_usable < log.n_long / 2).sum())}).to_csv(a.out / "flow.csv")
    design.available(st).to_csv(a.out / "gate.csv", index=False)

    for v, s in studies.items():
        for src in ((CONN, TASK) if v == "main" else (CONN,)):
            t0 = time.time()
            g = longitudinal.gtheory(s, src, max_elements=a.gtheory_elements, rng=0)
            g.components.to_csv(a.out / f"gtheory_components_{v}_{src[2].replace('/', '_')}.csv", index=False)
            fp = longitudinal.fingerprint(s, src, common_only=False, n_perm=a.n_perm, rng=0) if src == CONN else None
            rows.append({"variant": v, "map": src[2], "Rc_single": g.Rc_single, "R1F_single": g.R1F_single,
                         "Rc_pooled": g.Rc, "R1F_pooled": g.R1F, "n_people": g.n_subjects, "n_sessions": g.n_sessions,
                         "fp_accuracy": np.nan if fp is None else float(fp.id_accuracy),
                         "fp_chance": np.nan if fp is None else float(fp.chance),
                         "fp_p": np.nan if fp is None else float(fp.pval)})
            print(f"{v} {src[2]}: {time.time() - t0:.0f} s", flush=True)
            pd.DataFrame(rows).to_csv(a.out / "reliability_fingerprint.csv", index=False)

    def counts(modality, measure):      # sessions with the measure; people with it in at least two sessions
        f = st.features[(st.features.modality == modality) & (st.features.measure == measure)].dropna(subset=["value"])
        return dict(n_sessions=len(f), n_people=int((f.groupby("subject").session.nunique() >= 2).sum()))
    icc = [longitudinal.icc_curve(st, f"fnirs:hbo_beta/task/{r}", common_only=False, rng=0)
           .assign(measure=r, **counts("fnirs", f"hbo_beta/task/{r}")) for r in REGIONS]
    icc.append(longitudinal.icc_curve(st, "ema:closeness", common_only=False, rng=0)
               .assign(measure="closeness", **counts("ema", "closeness")))
    pd.concat(icc).to_csv(a.out / "icc_curves.csv", index=False)

    growth = []
    for res, tm in (("iid", "order"), ("ar1", "order"), ("car1", "start")):
        g = longitudinal.growth_curve(st, "ema:closeness", residual=res, time=tm).table.iloc[0]
        unit = 7.0 if tm == "start" else 1.0          # per week on elapsed days, per visit on order
        growth.append({"residual": res, "time": tm, "slope": g.slope * unit, "se": g.slope_se * unit,
                       "p": g.slope_p, "rho": g.rho, "p_lrt_residual": g.p_lrt_residual})
    pd.DataFrame(growth).to_csv(a.out / "growth_closeness.csv", index=False)

    ys = [f"fnirs:hbo_beta/task/{r}" for r in REGIONS]
    cp = pd.concat([bh(coupling.coupling(st, ys, ["ema:closeness"], covariates=("order",), residual=res,
                                         time=tm).table.assign(residual=res))
                    for res, tm in (("iid", "order"), ("car1", "start"))])
    cp.to_csv(a.out / "coupling_closeness.csv", index=False)

    # people were recorded in pairs: nest them in dyads (random intercept per pair and per person)
    w = st.wide().reset_index() if "subject" not in st.wide().columns else st.wide()
    w["dyad"] = w["subject"].astype(str).map(cl.drop_duplicates("subject").set_index("subject")["dyad"])
    w = w.rename(columns=lambda c: c.replace(":", "_").replace("/", "_"))
    sens = []

    def fit(formula, d, nested):
        try:
            return _fit(formula, d, nested)
        except np.linalg.LinAlgError:      # too few pairs for the nested model (a quick run)
            return None

    def _fit(formula, d, nested):
        if nested:
            return smf.mixedlm(formula, d, groups=d["dyad"], re_formula="1",
                               vc_formula={"person": "0 + C(subject)"}).fit(reml=True)
        return smf.mixedlm(formula, d, groups=d["subject"]).fit(reml=True)
    d = w.dropna(subset=["ema_closeness", "order"])
    for nested in (False, True):
        m = fit("ema_closeness ~ order", d, nested)
        if m is not None:
            sens.append({"outcome": "closeness", "term": "order", "pairs": nested, "beta": m.params["order"],
                         "se": m.bse["order"], "p": m.pvalues["order"]})
    for r in REGIONS:
        y = f"fnirs_hbo_beta_task_{r}"
        d = w.dropna(subset=[y, "ema_closeness", "order"]).copy()
        d["x_b"] = d.groupby("subject")["ema_closeness"].transform("mean")
        d["x_w"] = d["ema_closeness"] - d["x_b"]
        d["x_b"] -= d.groupby("subject")["x_b"].first().mean()
        for nested in (False, True):
            m = fit(f"{y} ~ x_w + x_b + order", d, nested)
            for term in (("x_w", "x_b") if m is not None else ()):
                sens.append({"outcome": r, "term": term, "pairs": nested, "beta": m.params[term],
                             "se": m.bse[term], "p": m.pvalues[term]})
    pd.DataFrame(sens).to_csv(a.out / "dyad_sensitivity.csv", index=False)
    print("done", flush=True)


if __name__ == "__main__":
    main()
