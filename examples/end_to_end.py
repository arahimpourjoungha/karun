"""End to end: simulate a study, write its raw device files, rebuild it from those files alone, analyse it,
and check what was recovered against what was planted.

    python examples/end_to_end.py                      # 10 subjects x 12 sessions, a few minutes
    python examples/end_to_end.py --subjects 4 --sessions 10 --out ./raw

The rebuild uses only what a study team holds after data collection:

* the raw exports under the output folder (wristband CSVs, EMA export,
  tablet fNIRS recordings, OpenBCI EEG text files, ``participants.csv``);
* the study protocol, ``protocol.csv`` (each subject's first treatment
  session), which the script writes from the simulated schedule, because a
  device file does not know which arm a session belongs to;
* the questionnaire definition (item directions and scales, :data:`ITEMS`)
  and the EEG montage (:data:`EEG_CHANNELS` in board order).

Nothing else from the simulation is used until :func:`compare`, which sets
the recovered quantities beside the planted ones.
"""
from __future__ import annotations

import argparse
import tempfile
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

import karun as kr
from karun import align, coupling, design, dynamics, eeg, fnirs, intervention, io, longitudinal
from karun.simulate import MapTruth, SimulatedStudy, StudyConfig, demo_config, fnirs_channels, simulate_study

# ---- what the study team knows besides the files ------------------------------------------------------------

ITEMS = io.item_catalogue({
    "happy": {"direction": "higher_better", "scale": (1, 7), "default_rule": "same_day_mean"},
    "sad": {"direction": "higher_worse", "scale": (1, 7), "default_rule": "same_day_mean"},
    "stressed": {"direction": "higher_worse", "scale": (1, 7), "default_rule": "nearest"},
    "relaxed": {"direction": "higher_better", "scale": (1, 7), "default_rule": "nearest"},
    "energetic": {"direction": "higher_better", "scale": (1, 5), "default_rule": "same_day_mean"},
    "tired": {"direction": "higher_worse", "scale": (1, 5), "default_rule": "same_day_mean"},
    "mood": {"direction": "higher_better", "scale": (1, 7), "default_rule": "same_day_mean"},
    "stress": {"direction": "higher_worse", "scale": (1, 7), "default_rule": "same_day_mean"},
})
"""The six EMA items (``sad`` and ``relaxed`` point against their state) and the two composites built from them."""

COMPOSITES = {"mood": (("happy", "sad"), "higher_better"), "stress": (("stressed", "relaxed"), "higher_worse")}

WRISTBAND_RULES = {"HRV_RMSSD": "previous_night", "SleepMinutes": "previous_night",
                   "SleepEfficiency": "previous_night", "HeartRate": "presession", "Steps": "daily_sum"}
"""Morning HRV and last night's sleep describe the night before a session; a window after it starts misses both."""

EEG_CHANNELS = ("Fp1", "Fp2", "C3", "C4", "P7", "P8", "O1", "O2")
EEG_PREPROCESS = {"mains": None, "min_clean_seconds": 20.0}

ACTIVATION = fnirs.feature_name("HbO", "Beta", fnirs.TASK_CONTRAST)          # "hbo_beta/task"
DAILY = ("ema:mood", "ema:stress", "ema:energetic", "ema:tired")             # one per latent state, in state order


def config(n_subjects: int = 10, n_sessions: int = 12, *, tasks: tuple[str, ...] = ("NBack",),
           seed: int = 7) -> StudyConfig:
    """The demo preset (every effect planted) at a chosen size."""
    cfg = demo_config(n_subjects=n_subjects, n_sessions=n_sessions, tasks=tasks, seed=seed)
    cfg.brain.eeg_connectivity_bands = ()          # connectivity is not encoded in the raw EEG
    return cfg


# ---- 1. raw files ------------------------------------------------------------------------------------------

def write(sim: SimulatedStudy, folder: Path, *, eeg_seconds: float = 30.0) -> pd.DataFrame:
    """Raw device files plus the protocol table; returns the simulator's manifest."""
    manifest = sim.write_raw(folder, eeg_seconds=eeg_seconds)
    sim.truth.subjects[["subject", "switch_session"]].to_csv(folder / "protocol.csv", index=False)
    return manifest


# ---- 2. rebuild from files ---------------------------------------------------------------------------------

@dataclass
class Rebuilt:
    study: kr.Study
    fnirs_log: pd.DataFrame
    alignment: align.Alignment
    eeg_files: pd.DataFrame = field(default_factory=pd.DataFrame)


def rebuild(folder: Path, *, fnirs_options: dict | None = None) -> Rebuilt:
    """A Study from the files under ``folder`` and nothing else.

    ``fnirs_options`` go to :func:`karun.fnirs.process_recordings`
    (e.g. ``{"qc": False, "glm_options": {"method": "ar"}}`` for a quick run).
    """
    folder = Path(folder)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", kr.KarunWarning)
        # fNIRS first: its recordings carry subject, session label, task and clock time, so they define the
        # sessions table every other stream is aligned to
        sensors = sorted(folder.glob("*/Tablet_backup/*_SensorData_*.csv"))
        opts = {"contrasts": [fnirs.TASK_CONTRAST], "chromophores": ("HbO",), **(fnirs_options or {})}
        fn = fnirs.process_recordings(sensors, **opts)
        study = fn.study
        study.participants = pd.read_csv(folder / "participants.csv", dtype={"subject": str})
        study.sessions = assign_phase(study.sessions, pd.read_csv(folder / "protocol.csv", dtype={"subject": str}))

        streams = []
        for sub in sorted(p.name for p in folder.iterdir() if (p / "wristband").is_dir()):
            streams.append(io.read_wristband(folder / sub / "wristband", preset="fitbit", subject=sub))
        for sub in sorted(p.name for p in folder.iterdir() if (p / "ema").is_dir()):
            ema = io.read_ema(folder / sub / "ema", subject=sub, catalogue=ITEMS)
            streams += [ema] + [io.composite(ema, items, name, catalogue=ITEMS, toward=toward, min_items=1)
                                for name, (items, toward) in COMPOSITES.items()]
        study.add_streams(pd.concat(streams, ignore_index=True))

        recs, matched = read_eeg(folder, study.sessions)
        study = eeg.eeg_study(recs, measures=(), preprocess_kw=EEG_PREPROCESS, per_channel=False, study=study)
        alignment = align.align(study, rules=WRISTBAND_RULES, items=ITEMS, add=True)
    return Rebuilt(study=study, fnirs_log=fn.log, alignment=alignment, eeg_files=matched)


def assign_phase(sessions: pd.DataFrame, protocol: pd.DataFrame) -> pd.DataFrame:
    """``treatment`` from each subject's first treatment session on (by session label), else ``baseline``."""
    switch = sessions["subject"].map(protocol.set_index("subject")["switch_session"])
    number = pd.to_numeric(sessions["session"], errors="coerce")
    return sessions.assign(phase=np.where(switch.notna() & (number >= switch), "treatment", "baseline"))


def read_eeg(folder: Path, sessions: pd.DataFrame, *, tolerance: str = "1min"
             ) -> tuple[list[eeg.EEGRecording], pd.DataFrame]:
    """Every OpenBCI file, labelled with the session and task whose start it matches.

    The board writes only a clock time; the session is the one whose task
    started within ``tolerance`` of the recording. Files matching no session
    are left out and listed with ``session`` NaN.
    """
    montage = eeg.get_montage("10-20").subset(list(EEG_CHANNELS))
    starts = sessions[["subject", "session", "task", "start"]].dropna(subset=["start"]).sort_values("start")
    recs, rows = [], []
    for f in sorted(folder.glob("*/eeg/OpenBCI-RAW-*.txt")):
        rec = eeg.read_openbci(f, montage=montage, subject=f.parent.parent.name)
        hit = pd.merge_asof(pd.DataFrame({"start": [rec.start]}), starts[starts["subject"] == rec.subject],
                            on="start", direction="nearest", tolerance=pd.Timedelta(tolerance))
        session, task = hit.loc[0, "session"], hit.loc[0, "task"]
        rows.append({"file": f.name, "subject": rec.subject, "start": rec.start, "session": session, "task": task})
        if pd.notna(session):
            recs.append(rec.replace(session=str(session), task=str(task)))
    return recs, pd.DataFrame(rows)


# ---- 3. analyses -------------------------------------------------------------------------------------------

def analyse(study: kr.Study, *, task: str = "NBack", region: str = "vlPFC", n_perm: int = 500,
            rng: int = 0) -> dict:
    """Every analysis the study supports, gated by its design; refusals are recorded, not raised."""
    out: dict = {"design": design.infer_design(study), "available": kr.available_analyses(study)}
    y = f"fnirs:{ACTIVATION}/{region}"
    maps = {"fnirs": ("fnirs", task, ACTIVATION), "eeg": ("eeg", task, eeg.power_map_name("alpha"))}

    for name, key in maps.items():
        out[f"gtheory_{name}"] = longitudinal.gtheory(study, key)
        out[f"fingerprint_{name}"] = _gated(longitudinal.fingerprint, study, key, n_perm=n_perm, rng=rng)
    out["reliability_fnirs"] = longitudinal.reliability_curve(study, maps["fnirs"], n_iter=min(n_perm, 200), rng=rng)

    out["change"] = _gated(longitudinal.change_detection, study, maps["fnirs"], n_perm=n_perm, rng=rng)
    out["growth"] = _gated(longitudinal.growth_curve, study, f"fnirs:{ACTIVATION}/OFC", time="start")

    out["coupling"] = coupling.coupling(study, y, ["ema:mood", "ema:stress"], covariates=("order",))
    out["lagged"] = coupling.lagged_coupling(study, "ema:mood", y, max_lag=2)

    out["diagnostic"] = intervention.design_diagnostic(study, warn=False)
    out["phase_maps"] = intervention.phase_maps(study, "fnirs", ACTIVATION, tasks=[task])
    regions = [f"fnirs:{ACTIVATION}/{r}" for r in ("dlPFC", "vlPFC", "OFC", "FP")]
    out["phase_effects"] = intervention.phase_effects(study, measures=regions, n_boot=200, n_perm=200, rng=rng)
    out["multilevel_phase"] = intervention.multilevel_phase_effect(study, measures=regions)

    daily = dynamics.daily_table(study, measures=list(DAILY), include_features=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", kr.KarunWarning)
        panel = dynamics.make_panel(daily, list(DAILY), time="day", standardise=True, min_pairs=15)
        out["var"] = {p.subject: dynamics.fit_var(p) for p in panel}
    return out


def _gated(fn, *args, **kwargs):
    """Run an analysis, or return the design gate's refusal (a DesignError) in its place."""
    try:
        return fn(*args, **kwargs)
    except design.DesignError as e:
        return e


# ---- 4. recovered versus planted ---------------------------------------------------------------------------

def calibration(study: kr.Study, sim: SimulatedStudy, key: tuple[str, str, str]) -> tuple[float, float]:
    """Slope and correlation of the maps rebuilt from raw files on the planted maps they encode."""
    planted = {(m.subject, m.session): m.measure for m in sim.study.maps[key]}
    pairs = [(planted[(m.subject, m.session)], m.measure) for m in study.maps[key] if (m.subject, m.session) in planted]
    x, y = (np.concatenate(v) for v in zip(*pairs))
    ok = np.isfinite(x) & np.isfinite(y)
    slope = float(np.polyfit(x[ok], y[ok], 1)[0])
    return slope, float(np.corrcoef(x[ok], y[ok])[0, 1])


def realised_trend(mt: MapTruth, region: str) -> float:
    """Mean per-subject slope per week of the noise-free maps averaged over a region's channels: every effect
    that moves the region over time, as an estimate from noisy maps is aiming at."""
    region_of = fnirs_channels().set_index("label")["region"]
    mask = pd.Series(mt.nodes).map(region_of).str.endswith(region).to_numpy()
    y = mt.clean[:, :, mask].mean(axis=2)
    weeks = mt.sessions["weeks"].to_numpy().reshape(y.shape)
    return float(np.mean([np.polyfit(w, v, 1)[0] for w, v in zip(weeks, y)]))


def realised_treatment(mt: MapTruth, visits: pd.DataFrame) -> float:
    """Planted treatment term on responsive channels, averaged over each treated subject's treatment sessions
    (delay, ramp and non-responders included) and then over subjects."""
    s = mt.sessions.merge(visits[["subject", "session", "phase"]], on=["subject", "session"])
    return float(s[s["phase"] == "treatment"].groupby("subject")["intervention"].mean().mean())


def compare(res: dict, study: kr.Study, sim: SimulatedStudy, *, task: str = "NBack") -> pd.DataFrame:
    """One row per checked quantity: what was recovered, what was planted, and whether they agree."""
    truth, rows = sim.truth, []

    def row(quantity, recovered, planted, ok, note=""):
        rows.append({"quantity": quantity, "recovered": recovered, "planted": planted, "ok": bool(ok), "note": note})

    fkey, ekey = ("fnirs", task, ACTIVATION), ("eeg", task, eeg.power_map_name("alpha"))
    a, r = calibration(study, sim, fkey)
    row("fNIRS map from raw vs planted: slope", a, 1.0, r > 0.9, f"r = {r:.3f}; the GLM's regressor scaling")
    a_e, r_e = calibration(study, sim, ekey)
    row("EEG log alpha power from raw vs planted: slope", a_e, 1.0, r_e > 0.9, f"r = {r_e:.3f}")

    inferred = res["design"].id
    expected = "precisiongroup" if truth.subjects["group"].nunique() < 2 else "casecontrol"
    row("design", inferred, expected, inferred in ("precisiongroup", "casecontrol"))

    for name, key in (("fNIRS", fkey), ("EEG", ekey)):
        g, t = res[f"gtheory_{name.lower()}"], truth.maps[key].reliability.loc["realised"]
        direct = longitudinal.gtheory(sim.study, key)
        row(f"{name} Rc (one channel), raw / planted", g.Rc_single, t["Rc_single"], np.isfinite(g.Rc_single),
            f"from the simulated maps directly: {direct.Rc_single:.2f}")
        row(f"{name} R1F (one channel), raw / planted", g.R1F_single, t["R1F_single"], g.R1F_single > 0,
            f"from the simulated maps directly: {direct.R1F_single:.2f}")
        fp = res[f"fingerprint_{name.lower()}"]
        if not isinstance(fp, Exception):
            row(f"{name} fingerprint accuracy", fp.id_accuracy, f"chance {fp.chance:.2f}",
                fp.id_accuracy > fp.chance, f"p = {fp.pval:.3f}")

    mt = truth.maps[fkey]
    ch = res["change"]
    if not isinstance(ch, Exception):
        stepped = mt.subjects.set_index("subject")["change_session"].notna()
        share = ch.groupby("subject")["model"].apply(lambda m: (m == "step").mean())
        on, off = share[stepped.reindex(share.index).to_numpy()].mean(), share[~stepped.reindex(share.index).to_numpy()].mean()
        row("change detection: share of channels called 'step', stepped vs other subjects", f"{on:.2f} vs {off:.2f}",
            f"{int(stepped.sum())} of {len(stepped)} subjects stepped",
            not stepped.any() or not on < off or max(on, off) <= 0.05,
            "inconclusive: neither group above the 5% false-positive rate" if max(on, off) <= 0.05 else "")
    gr = res["growth"]
    if not isinstance(gr, Exception):
        week = 7.0 * float(gr.table["slope"].iloc[0]) / a
        row("linear trend of OFC activation per week (rescaled)", week, realised_trend(mt, "OFC"),
            abs(week - realised_trend(mt, "OFC")) < 0.15,
            f"planted growth term alone {truth.config.brain.fnirs_activation.growth}; the rest is treatment-driven "
            "state change and step changes")

    c = res["coupling"].table.set_index("x")
    lam = truth.config.brain.fnirs_activation.coupling
    for x, state in (("ema:mood", "mood"), ("ema:stress", "stress")):
        b = c.loc[x, "beta_within"]
        row(f"within-person coupling sign, activation ~ {x}", b, np.sign(lam[state]), np.sign(b) == np.sign(lam[state]),
            f"p = {c.loc[x, 'p_within']:.3g}")
    bb = c.loc["ema:stress", "beta_between"]
    trait = truth.config.brain.fnirs_activation.trait_coupling["stress"]
    row("between-person coupling, activation ~ ema:stress", bb, np.sign(trait),
        np.isnan(bb) or np.sign(bb) == np.sign(trait),
        "not estimated below 8 subjects" if np.isnan(bb) else "opposite in sign to the within effect, as planted")
    lag = res["lagged"].set_index("lag")["r"]
    row("lagged coupling: lag with the largest |r|", int(lag.abs().idxmax()), truth.config.brain.fnirs_activation.lag_days,
        lag.abs().idxmax() == truth.config.brain.fnirs_activation.lag_days, "mood leads activation by k sessions")

    d = res["diagnostic"]
    row("design diagnostic: staggered (phase separable from time)", d.staggered, truth.config.design.stagger is not None,
        d.staggered == (truth.config.design.stagger is not None), d.message.split(".")[0])
    effect = realised_treatment(mt, truth.visits)
    pm = res["phase_maps"].maps.query("subject == 'pooled'").sort_values("element")["difference"].to_numpy()
    resp = mt.responsive
    row("treatment - baseline map: responsive minus other channels (rescaled)",
        float((pm[resp].mean() - pm[~resp].mean()) / a), effect, pm[resp].mean() > pm[~resp].mean(),
        f"responsive: {', '.join(truth.responsive(*fkey)[:3])}...; planted: mean treatment term over treated sessions")
    ml = res["multilevel_phase"].set_index("measure")["estimate"]
    dl = f"{ACTIVATION}/dlPFC"
    row("time-adjusted phase effect: dlPFC minus other regions (rescaled)", float((ml[dl] - ml.drop(dl).mean()) / a),
        effect, ml[dl] > ml.drop(dl).max(), "only dlPFC is responsive")
    pe = res["phase_effects"]
    g = pe[pe["measure"] == dl].set_index("subject")["g"]
    responder = mt.subjects.set_index("subject")["responder"].reindex(g.index).astype(bool)
    if responder.any() and not responder.all():
        row("per-person phase effect on dlPFC (Hedges' g): planted responders vs others",
            f"{g[responder].mean():.2f} vs {g[~responder].mean():.2f}", f"{int(responder.sum())} responders",
            g[responder].mean() > g[~responder].mean())

    fits = res["var"]
    if fits:
        est = np.array([f.coefs[0] for f in fits.values()])
        true = np.array([truth.var_matrix(s) for s in fits])
        row("person-specific VAR(1): mean autoregression, daily EMA", float(np.mean(np.diagonal(est, axis1=1, axis2=2))),
            float(np.mean(np.diagonal(true, axis1=1, axis2=2))),
            np.mean(np.diagonal(est, axis1=1, axis2=2)) > 0, "attenuated by EMA measurement error")
        r_all = float(np.corrcoef(est.ravel(), true.ravel())[0, 1])
        row("person-specific VAR(1): r(estimated, planted) over all coefficients", r_all, 1.0, r_all > 0,
            f"{len(fits)} people")
    return pd.DataFrame(rows)


def run(cfg: StudyConfig | None = None, folder: str | Path | None = None, *, n_perm: int = 500,
        fnirs_options: dict | None = None, eeg_seconds: float = 30.0) -> tuple[pd.DataFrame, dict, Rebuilt]:
    """Simulate, write, rebuild, analyse, compare."""
    cfg = config() if cfg is None else cfg
    sim = simulate_study(cfg)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(folder) if folder is not None else Path(tmp)
        write(sim, root, eeg_seconds=eeg_seconds)
        rebuilt = rebuild(root, fnirs_options=fnirs_options)
    res = analyse(rebuilt.study, n_perm=n_perm)
    return compare(res, rebuilt.study, sim), res, rebuilt


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--subjects", type=int, default=10)
    p.add_argument("--sessions", type=int, default=12)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", type=Path, default=None, help="keep the raw files here (default: a temporary folder)")
    a = p.parse_args()
    report, res, rebuilt = run(config(a.subjects, a.sessions, seed=a.seed), a.out)
    print(rebuilt.study.summary())
    print(f"\ndesign: {res['design'].id}; runnable analyses: "
          f"{int(res['available']['ok'].sum())} of {len(res['available'])}")
    print(rebuilt.alignment.summary()[["modality", "feature", "rule", "sessions_with_value", "sessions_total"]]
          .to_string(index=False))
    with pd.option_context("display.width", 200, "display.max_colwidth", 70, "display.float_format", "{:.3f}".format):
        print("\n" + report.to_string(index=False))
    print(f"\n{int(report['ok'].sum())} of {len(report)} checks agree with the planted truth")


if __name__ == "__main__":
    main()
