"""E10. End to end: raw device files -> rebuilt Study -> analyses -> recovered versus planted.

Design
------
The worked example (``examples/end_to_end.py``) is run as it stands: a
demo-preset study (every effect planted; 10 people x 12 sessions, one task)
is simulated, written out as raw device files (wristband CSVs, EMA export,
tablet fNIRS recordings, OpenBCI EEG text files) plus the protocol table,
rebuilt from those files alone (:func:`end_to_end.rebuild`), analysed by
every analysis its design supports (:func:`end_to_end.analyse`) and compared
with the planted truth (:func:`end_to_end.compare`). The figure shows how
faithfully the raw-file pipeline reproduces the planted maps, and every
check of recovered against planted quantities.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import _common as C
from _common import style

NAME = "e10_end_to_end"
TITLE = "End to end from raw files"
OUTPUTS = {
    "e10_end_to_end.pdf/.png": "Figure E10: maps rebuilt from raw fNIRS/EEG files vs planted maps; every recovered-vs-"
                               "planted check of the worked example, labelled by what it can show.",
    "e10_checks.csv": "The worked example's comparison table: quantity, recovered, planted, ok, note, kind.",
    "e10_alignment.csv": "Coverage of every aligned stream feature in the rebuilt study.",
}


def map_pairs(study, sim, key, n: int = 4000, seed: int = 0) -> pd.DataFrame:
    planted = {(m.subject, m.session): m.measure for m in sim.study.maps[key]}
    xs, ys = [], []
    for m in study.maps[key]:
        if (m.subject, m.session) in planted:
            xs.append(np.ravel(planted[(m.subject, m.session)]))
            ys.append(np.ravel(m.measure))
    x, y = np.concatenate(xs), np.concatenate(ys)
    ok = np.isfinite(x) & np.isfinite(y)
    idx = np.random.default_rng(seed).permutation(np.flatnonzero(ok))[:n]
    return pd.DataFrame({"planted": x[idx], "rebuilt": y[idx]})


def run(ctx: C.Context) -> dict:
    import end_to_end as e2e
    from karun.simulate import simulate_study
    n_sub, n_ses = (4, 8) if ctx.quick else (10, 12)
    cfg = e2e.config(n_sub, n_ses)
    opts = {"qc": False, "glm_options": {"method": "ar"}} if ctx.quick else None
    with tempfile.TemporaryDirectory() as tmp:
        report, res, rebuilt = e2e.run(cfg, Path(tmp), n_perm=200 if ctx.quick else 500, fnirs_options=opts)
    sim = simulate_study(cfg)
    report = report.assign(kind=[check_kind(r.quantity, r.recovered, r.planted, r.ok) for r in report.itertuples()])
    ctx.table(report.assign(recovered=report["recovered"].astype(str), planted=report["planted"].astype(str)),
              "e10_checks")
    ctx.table(rebuilt.alignment.summary(), "e10_alignment")
    fkey = ("fnirs", "NBack", e2e.ACTIVATION)
    from karun.eeg import power_map_name
    ekey = ("eeg", "NBack", power_map_name("alpha"))
    pairs = {"fNIRS activation (HbO beta)": map_pairs(rebuilt.study, sim, fkey),
             "EEG log10 alpha power": map_pairs(rebuilt.study, sim, ekey)}
    plot(ctx, report, pairs)
    return {"n_subjects": n_sub, "n_sessions": n_ses, "design": str(res["design"].id),
            "checks_passed": int(report["ok"].sum()), "checks_total": int(len(report)),
            "failed_checks": report.loc[~report["ok"], "quantity"].tolist(),
            "checks_by_kind": {k: int(v) for k, v in report["kind"].value_counts().items()},
            "fnirs_map_r": C.r4(np.corrcoef(*pairs["fNIRS activation (HbO beta)"].to_numpy().T)[0, 1]),
            "eeg_map_r": C.r4(np.corrcoef(*pairs["EEG log10 alpha power"].to_numpy().T)[0, 1])}


# What each check of the worked example can show. "exact" and "close" compare a
# recovered number or label with the planted one (close: within 10%); "up to
# scale" is a correlation with the planted values whose slope depends on units;
# "direction" only checks a sign, an ordering or a better-than-chance result;
# "inconclusive" marks the change-detection check when neither group of people
# has steps called above the test's 5% false-positive rate, so the comparison
# shows nothing either way.
_EXACT = ("design", "design diagnostic", "lagged coupling")
_CLOSE = ("EEG log alpha power", "fNIRS Rc", "fNIRS R1F", "EEG Rc", "EEG R1F", "treatment - baseline map")
_SCALE = ("fNIRS map from raw",)
_INCONCLUSIVE = ("change detection",)
KIND_LABEL = {"exact": "exact", "close": "within 10%", "scale": "up to scale", "direction": "direction only",
              "inconclusive": "inconclusive", "fail": "FAIL"}


def check_kind(quantity: str, recovered, planted, ok: bool) -> str:
    if not ok:
        return "fail"
    if quantity.startswith(_INCONCLUSIVE):
        rates = [float(v) for v in str(recovered).split(" vs ")]
        return "inconclusive" if max(rates) <= 0.05 else "direction"
    if quantity.startswith(_SCALE):
        return "scale"
    if quantity.startswith(_EXACT):
        return "exact" if str(recovered) == str(planted) else "fail"
    if quantity.startswith(_CLOSE):
        rec, pl = float(recovered), float(planted)
        return "close" if abs(rec - pl) <= 0.10 * abs(pl) else "direction"
    return "direction"


def _fmt(v) -> str:
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (float, np.floating)):
        return f"{v:.3g}"
    return str(v)


def plot(ctx, report: pd.DataFrame, pairs: dict) -> None:
    import matplotlib.pyplot as plt
    style.use()
    n = len(report)
    fig = plt.figure(figsize=(style.WIDTH, max(3.6, 0.2 * n + 1.0)), layout="constrained")
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 3.2])
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0])]
    for ax, (name, P) in zip(axes, pairs.items()):
        ax.scatter(P["planted"], P["rebuilt"], s=2, alpha=0.3, lw=0, color=style.SERIES[0])
        b = np.polyfit(P["planted"], P["rebuilt"], 1)
        r = np.corrcoef(P["planted"], P["rebuilt"])[0, 1]
        xx = np.array([P["planted"].min(), P["planted"].max()])
        ax.plot(xx, np.polyval(b, xx), color=style.SERIES[1], lw=1, label=f"slope {b[0]:.2f}, r = {r:.3f}")
        ax.set_xlabel("planted map value")
        ax.set_ylabel("rebuilt from raw file")
        ax.set_title(name.split(" (")[0])
        ax.legend(loc="upper left", fontsize=5.5)
    ax = fig.add_subplot(gs[:, 1])
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(n + 0.5, -1.2)
    cols = [(0.0, "check", "left"), (0.62, "recovered", "right"), (0.80, "planted", "right"), (0.99, "", "right")]
    for x, h, ha in cols:
        ax.text(x, -0.6, h, fontweight="bold", ha=ha, va="center", fontsize=6.2)
    for i, r in enumerate(report.itertuples()):
        if i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5, color="#f4f3ef", lw=0, zorder=0)
        q = r.quantity if len(r.quantity) <= 74 else r.quantity[:72] + "..."
        ax.text(0.0, i, q, va="center", fontsize=5.6)
        ax.text(0.62, i, _fmt(r.recovered)[:30], va="center", ha="right", fontsize=5.6)
        ax.text(0.80, i, _fmt(r.planted)[:30], va="center", ha="right", fontsize=5.6)
        colour = {"fail": style.BAD, "inconclusive": style.BAD, "direction": style.INK_MUTED}.get(r.kind, style.GOOD)
        ax.text(0.99, i, KIND_LABEL[r.kind], va="center", ha="right", fontsize=5.6, fontweight="bold", color=colour)
    counts = report["kind"].value_counts()
    summary = ", ".join(f"{counts[k]} {KIND_LABEL[k]}" for k in KIND_LABEL if k in counts)
    ax.set_title(f"c   Recovered vs planted, {n} checks: {summary}", loc="left", fontweight="bold")
    style.label_panels(axes)
    ctx.figure(fig, NAME)


if __name__ == "__main__":
    C.main(__import__(__name__))
