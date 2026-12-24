"""E2. Reliability of within-person change (R_c) versus of between-person differences (R_1F).

Design
------
All maps are the 31-channel fNIRS activation family of the simulator
(:func:`karun.simulate.simulate_study`, null preset otherwise), whose
generating model is ``y = c + p + pc + ps + e`` with known variance components.
Planted coefficients are the closed-form *population* values
(``MapTruth.reliability``); R values are for one element unless stated.

(a) Double dissociation. A *state* measure (person x session variance 1.0,
person and person x channel 0.05) and a *trait* measure (person and person x
channel 1.0, person x session 0.02), error 1 and channel 1 in both; 10 people
x 12 sessions, ``n_dissoc`` studies each. :func:`~karun.longitudinal.gtheory`
gives R_c and R_1F; :func:`~karun.longitudinal.fingerprint` the
identification accuracy that rewards the trait measure.

(b) Recovery across designs. Variance components drawn log-uniformly
(0.05-1.5; error 1) per study, 8 people x 10 sessions: estimated against
planted R_c and R_1F.

(c) Precision against sessions and elements. A balanced measure (person,
person x session and person x channel variance 0.5 each, error 1) with 4-24
sessions (10 people; single-channel coefficients from all 31 channels) and
with a random subset of 2-31 channels (12 sessions; ``max_elements``): R_c
and R_1F over the k channels used, against the planted ``ps / (ps + e/k)``
and ``(p + pc/k) / (p + pc/k + e/k)``.

(d-f) Reliability curve, Spearman-Brown and the session planner. Three people
x 30 sessions per study, error variance drawn uniformly in 0.5-6 per study so
single-session map reliability spans a wide range. A person's planted
single-session reliability is ``rho_i = s2_i / (s2_i + var_e)`` with ``s2_i``
the across-channel variance of their noise-free stable map (channel pattern
plus person x channel). :func:`~karun.longitudinal.plan_sessions`
fits rho from the observed curve; the curve is compared with
``sqrt(R(n_ref) R(k))`` at the planted rho, and the planner's rho and k*
(sessions for reliability 0.8) with the planted ones.

(g, h) Dependent channels. The G-theory model treats residuals as
independent across elements; fNIRS channels share systemic physiology and
optodes. Maps on the 31 long channels (10 people x 12 sessions; person,
person x session, channel and person x channel variance 0.5, 0.5, 1 and
0.5) get residuals of variance 1 with spatial correlation
``exp(-d / L)`` between channel midpoints ``d`` mm apart (L = 0, 10, 20, 30
mm) plus a session artefact of variance ``a`` shared by every channel of one
session (a = 0, 0.25, 0.5), which the model cannot tell from a person x
session effect. The target is the reliability with which the 31-channel
average tracks the planted person x session (neural) change,
``ps / (ps + a + 1'S1 / k^2)`` with ``S`` the residual covariance;
estimated R_c over 31 channels is compared with it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import _common as C
from _common import ACTIVATION, style

NAME = "e02_reliability"
TITLE = "Reliability of change versus differences"
OUTPUTS = {
    "e02_reliability.pdf/.png": "Figure E2: Rc/R1F double dissociation, recovery, precision vs sessions/elements, "
                                "dependent channels and a shared session artefact.",
    "e02_reliability_planning.pdf/.png": "Figure E2, session planning: reliability curve vs Spearman-Brown, "
                                         "session planner vs planted.",
    "e02_dissociation.csv": "Per replicate: measure (state/trait), estimated Rc_single, R1F_single, fingerprint "
                            "accuracy, planted Rc_single, R1F_single.",
    "e02_recovery.csv": "Per replicate with random variance components: planted and estimated Rc_single, R1F_single.",
    "e02_precision.csv": "Per replicate: varied factor (sessions or elements), its value, estimated and planted Rc and "
                         "R1F over the elements used.",
    "e02_planner.csv": "Per person: planted rho and k* (target 0.8), planner rho, rho band, k_needed, k band, "
                       "n_reference.",
    "e02_curve.csv": "Reliability curve of the example person: k, r, r_lo, r_hi, Spearman-Brown prediction at planted "
                     "rho.",
}


def effects(var_p, var_ps, var_pc, var_e=1.0, var_c=1.0):
    from karun.simulate import MapEffects
    return MapEffects(var_person=var_p, var_person_session=var_ps, var_channel=var_c, var_person_channel=var_pc,
                      var_error=var_e, responsive=("dlPFC",))


MEASURES = {"state": dict(var_p=0.05, var_ps=1.0, var_pc=0.05), "trait": dict(var_p=1.0, var_ps=0.02, var_pc=1.0)}
BALANCED = dict(var_p=0.5, var_ps=0.5, var_pc=0.5)


def planted(sim, which="population"):
    return sim.truth.maps[ACTIVATION].reliability.loc[which]


def dissociation(arg) -> dict:
    from karun.longitudinal import fingerprint, gtheory
    measure, seed = arg
    sim = C.brain_study(10, 12, seed, effects(**MEASURES[measure]))
    g = gtheory(sim.study, ACTIVATION, rng=seed)
    fp = fingerprint(sim.study, ACTIVATION, n_perm=1, rng=seed)
    t = planted(sim)
    return dict(measure=measure, seed=seed, Rc=g.Rc_single, R1F=g.R1F_single, fingerprint=fp.id_accuracy,
                chance=fp.chance, Rc_planted=t["Rc_single"], R1F_planted=t["R1F_single"])


def recovery(seed: int) -> dict:
    from karun.longitudinal import gtheory
    rng = np.random.default_rng(seed)
    v = np.exp(rng.uniform(np.log(0.05), np.log(1.5), 3))
    sim = C.brain_study(8, 10, seed, effects(*v))
    g = gtheory(sim.study, ACTIVATION, rng=seed)
    t = planted(sim)
    return dict(seed=seed, var_p=v[0], var_ps=v[1], var_pc=v[2], Rc=g.Rc_single, R1F=g.R1F_single,
                Rc_planted=t["Rc_single"], R1F_planted=t["R1F_single"])


def precision(arg) -> dict:
    from karun.longitudinal import gtheory
    factor, value, seed = arg
    sessions, k = (value, 31) if factor == "sessions" else (12, value)
    sim = C.brain_study(10, sessions, seed, effects(**BALANCED))
    g = gtheory(sim.study, ACTIVATION, max_elements=k, rng=seed)
    V = sim.truth.maps[ACTIVATION].variance["population"]
    p, ps, pc, e = (V[c] for c in ("person", "person_session", "person_channel", "error"))
    k = g.n_elements
    return dict(factor=factor, value=value, seed=seed, k=k, Rc=g.Rc, R1F=g.R1F, Rc_single=g.Rc_single,
                R1F_single=g.R1F_single, Rc_planted=ps / (ps + e / k), R1F_planted=(p + pc / k) / (p + pc / k + e / k),
                Rc_single_planted=ps / (ps + e), R1F_single_planted=(p + pc) / (p + pc + e))


def planner(seed: int) -> tuple[list[dict], pd.DataFrame]:
    from karun.longitudinal import plan_sessions, sessions_for, spearman_brown
    rng = np.random.default_rng(seed)
    var_e = float(rng.uniform(0.5, 6.0))
    sim = C.brain_study(3, 30, seed, effects(0.3, 0.3, 0.5, var_e=var_e))
    mt = sim.truth.maps[ACTIVATION]
    # the noise-free map averaged over sessions; person and session levels are constant over channels
    s2 = mt.clean.mean(axis=1).var(axis=1, ddof=1)
    rho_true = s2 / (s2 + var_e)
    plan = plan_sessions(sim.study, ACTIVATION, target=0.8, n_iter=200, rng=seed)
    rows = []
    for (i, sb), rt in zip(enumerate(mt.subjects["subject"]), rho_true):
        r = plan.per_subject.set_index("subject").loc[sb]
        rows.append(dict(seed=seed, subject=sb, var_e=var_e, rho_true=rt, k_true=float(sessions_for(rt, 0.8)),
                         rho=r["rho"], rho_lo=r["rho_lo"], rho_hi=r["rho_hi"], k_needed=r["k_needed"],
                         k_lo=r["k_lo"], k_hi=r["k_hi"]))
    sb = mt.subjects["subject"].iloc[0]
    cur = plan.curve[plan.curve["subject"] == sb][["k", "r", "r_lo", "r_hi", "overlap", "n_reference"]].copy()
    cur["sb_prediction"] = np.sqrt(spearman_brown(rho_true[0], cur["n_reference"]) * spearman_brown(rho_true[0], cur["k"]))
    cur["rho_true"] = rho_true[0]
    return rows, cur


DEP_L = (0.0, 10.0, 20.0, 30.0)
DEP_A = (0.0, 0.25, 0.5)


def _channel_distances() -> np.ndarray:
    from karun.viz.brain import channel_positions
    xyz = channel_positions()[["x", "y", "z"]].to_numpy(float)
    return np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)


def dependence(arg) -> dict:
    from wnirs.analysis import SessionMeasure

    from karun import Study
    from karun.longitudinal import gtheory
    L, a, seed = arg
    rng = np.random.default_rng(seed)
    D = _channel_distances()
    k = len(D)
    S = np.nan_to_num(np.exp(-D / L), nan=0.0) if L > 0 else np.eye(k)   # a channel without a position: independent
    np.fill_diagonal(S, 1.0)
    w, V = np.linalg.eigh(S)                 # channels sharing a midpoint make S singular
    chol = V * np.sqrt(np.clip(w, 0, None))
    n_sub, n_ses, var_p, var_ps, var_c, var_pc = 10, 12, 0.5, 0.5, 1.0, 0.5
    c = rng.normal(0, np.sqrt(var_c), k)
    maps, rows = [], []
    for i in range(n_sub):
        p, pc = rng.normal(0, np.sqrt(var_p)), rng.normal(0, np.sqrt(var_pc), k)
        for j in range(n_ses):
            y = (p + rng.normal(0, np.sqrt(var_ps)) + np.sqrt(a) * rng.normal() + c + pc
                 + chol @ rng.standard_normal(k))
            sb, ses = f"s{i + 1:02d}", str(j + 1)
            maps.append(SessionMeasure(subject=sb, session=ses, measure=y, task="rest"))
            rows.append(dict(subject=sb, session=ses, start=pd.Timestamp("2026-01-05") + pd.Timedelta(days=j),
                             order=float(j + 1), phase=None, task="rest"))
    sessions = pd.DataFrame(rows)
    sessions["end"] = sessions["start"] + pd.Timedelta(minutes=30)
    st = Study(sessions=sessions)
    st.add_maps("fnirs", "rest", "hbo_beta", maps)
    g = gtheory(st, ("fnirs", "rest", "hbo_beta"), rng=seed)
    err_mean = float(S.sum()) / k**2
    comp = g.components.set_index("component")["variance"]
    return dict(L=L, a=a, seed=seed, k=k, Rc=g.Rc, Rc_single=g.Rc_single,
                Rc_true=var_ps / (var_ps + a + err_mean), Rc_independent=var_ps / (var_ps + 1.0 / k),
                k_eff=1.0 / err_mean, var_ps_est=float(comp["personSession"]),
                var_e_est=float(comp["residual"]))


def run(ctx: C.Context) -> dict:
    nd = ctx.n(100, 6)
    D = pd.DataFrame(ctx.map(dissociation, [(m, 1000 + i + (0 if m == "state" else 50_000))
                                            for m in MEASURES for i in range(nd)], chunksize=4))
    ctx.table(D, "e02_dissociation")
    R = pd.DataFrame(ctx.map(recovery, [2000 + i for i in range(ctx.n(200, 12))], chunksize=4))
    ctx.table(R, "e02_recovery")
    npr = ctx.n(40, 3)
    grid = [("sessions", v) for v in (4, 6, 8, 12, 16, 24)] + [("elements", v) for v in (2, 4, 8, 16, 31)]
    P = pd.DataFrame(ctx.map(precision, [(f, v, 3000 + 100 * j + i) for j, (f, v) in enumerate(grid)
                                         for i in range(npr)], chunksize=4))
    ctx.table(P, "e02_precision")
    out = ctx.map(planner, [4000 + i for i in range(ctx.n(80, 6))])
    PL = pd.DataFrame([r for rows, _ in out for r in rows])
    ctx.table(PL, "e02_planner")
    # the example curve: the study whose first person's planted rho is closest to 0.3 (a typical noisy map)
    curve = min((c for _, c in out), key=lambda c: abs(c["rho_true"].iloc[0] - 0.3))
    ctx.table(curve, "e02_curve")
    DEP = pd.DataFrame(ctx.map(dependence, [(L, a, 5000 + 1000 * i + 100 * j + r) for i, L in enumerate(DEP_L)
                                            for j, a in enumerate(DEP_A) for r in range(ctx.n(40, 3))],
                               chunksize=4))
    ctx.table(DEP, "e02_dependence")
    plot(ctx, D, R, P, PL, curve, DEP)

    def err(df, col):
        d = df[col] - df[f"{col}_planted"]
        return {"bias": C.r4(d.mean()), "rmse": C.r4(np.sqrt((d ** 2).mean())),
                "r": C.r4(np.corrcoef(df[col], df[f"{col}_planted"])[0, 1])}

    g = D.groupby("measure")
    ok = PL.dropna(subset=["rho"])
    within = (ok["k_lo"] <= ok["k_true"]) & (ok["k_true"] <= ok["k_hi"])
    return {
        "dissociation": {m: {"Rc_est": C.r4(g.get_group(m)["Rc"].mean()), "Rc_planted": C.r4(g.get_group(m)["Rc_planted"].mean()),
                             "R1F_est": C.r4(g.get_group(m)["R1F"].mean()),
                             "R1F_planted": C.r4(g.get_group(m)["R1F_planted"].mean()),
                             "fingerprint_accuracy": C.r4(g.get_group(m)["fingerprint"].mean())} for m in MEASURES},
        "recovery_Rc_single": err(R, "Rc"), "recovery_R1F_single": err(R, "R1F"),
        "precision_sd_Rc_single_by_sessions": {int(v): C.r4(q["Rc_single"].std()) for v, q in P[P.factor == "sessions"].groupby("value")},
        "precision_bias_by_channels": {int(v): {"Rc": C.r4((q["Rc"] - q["Rc_planted"]).mean()),
                                                "R1F": C.r4((q["R1F"] - q["R1F_planted"]).mean())}
                                       for v, q in P[P.factor == "elements"].groupby("value")},
        "planner_rho": {"bias": C.r4((ok["rho"] - ok["rho_true"]).mean()),
                        "r": C.r4(np.corrcoef(ok["rho"], ok["rho_true"])[0, 1])},
        "planner_k_median_ratio": C.r4(np.median(ok["k_needed"] / ok["k_true"])),
        "planner_k_band_contains_planted": C.r4(within.mean()),
        "dependence": {f"L{int(L)}_a{a}": {"Rc31_est": C.r4(q["Rc"].mean()), "Rc31_true": C.r4(q["Rc_true"].mean()),
                                            "k_eff": C.r4(q["k_eff"].mean()),
                                            "var_ps_est": C.r4(q["var_ps_est"].mean())}
                       for (L, a), q in DEP.groupby(["L", "a"])},
    }


def plot(ctx, D, R, P, PL, curve, DEP) -> None:
    """Two figures: the coefficients (main text) and session planning (supplement)."""
    fig, axes = style.figure(2, 4, height=4.5)
    fig2, axes2 = style.figure(1, 3, height=2.3)
    colors = {"state": style.SERIES[0], "trait": style.SERIES[1]}

    ax = axes[0]
    labels = ["R$_c$", "R$_{1F}$", "finger-\nprint"]
    for j, m in enumerate(MEASURES):
        q = D[D.measure == m]
        x = np.arange(3) + (j - 0.5) * 0.36
        vals = [q["Rc"], q["R1F"], q["fingerprint"]]
        ax.bar(x, [v.mean() for v in vals], width=0.34, color=colors[m], label=f"{m} measure")
        ax.errorbar(x, [v.mean() for v in vals], yerr=[v.std() for v in vals], fmt="none", ecolor=style.INK, lw=0.8)
        ax.scatter(x[:2], [q["Rc_planted"].mean(), q["R1F_planted"].mean()], marker="_", s=120, color=style.TRUTH,
                   zorder=3, label="planted" if j == 0 else None)
    ax.set_xticks(range(3), labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("estimate (mean ± SD)")
    ax.set_title("Double dissociation")
    ax.legend(loc="upper center", fontsize=5.5, ncol=1)

    for ax, col, name in ((axes[1], "Rc", "R$_c$"), (axes[2], "R1F", "R$_{1F}$")):
        ax.scatter(R[f"{col}_planted"], R[col], s=6, color=style.SERIES[0], alpha=0.6, lw=0)
        style.identity(ax, 0, 1)
        ax.set_xlabel(f"planted {name} (one channel)")
        ax.set_ylabel(f"estimated {name}")
        ax.set_title(f"{name} recovery")

    ax = axes[3]
    q = P[P.factor == "sessions"]
    for col, c, name in (("Rc", style.SERIES[0], "R$_c$"), ("R1F", style.SERIES[1], "R$_{1F}$")):
        s = q.groupby("value")[f"{col}_single"]
        x = s.mean().index.to_numpy()
        ax.plot(x, s.mean(), color=c, marker="o", ms=3, label=name)
        style.band(ax, x, s.quantile(0.05), s.quantile(0.95), c)
        ax.plot(x, q.groupby("value")[f"{col}_single_planted"].mean(), color=style.TRUTH, ls="--", lw=0.8)
    ax.plot([], [], color=style.TRUTH, ls="--", lw=0.8, label="planted")
    ax.set_xlabel("sessions per person")
    ax.set_ylabel("one-channel R (mean, 5-95%)")
    ax.set_title("Precision vs sessions")
    ax.set_ylim(0, 1)
    ax.legend(loc="upper right", fontsize=5.5, ncol=3, handlelength=1.2, columnspacing=0.8)

    ax = axes[4]
    q = P[P.factor == "elements"]
    for col, c, name in (("Rc", style.SERIES[0], "R$_c$"), ("R1F", style.SERIES[1], "R$_{1F}$")):
        s = q.groupby("value")[col]
        x = s.mean().index.to_numpy()
        ax.plot(x, s.mean(), color=c, marker="o", ms=3, label=name)
        style.band(ax, x, s.quantile(0.05), s.quantile(0.95), c)
        ax.plot(x, q.groupby("value")[f"{col}_planted"].mean(), color=style.TRUTH, ls="--", lw=0.8)
    ax.set_xscale("log", base=2)
    ax.set_xticks([2, 4, 8, 16, 31], ["2", "4", "8", "16", "31"])
    ax.set_xlabel("channels used (k)")
    ax.set_ylabel("R over k channels (5-95%)")
    ax.set_title("Precision vs channels")
    ax.set_ylim(0, 1)
    ax.legend(loc="lower right", fontsize=5.5)

    ax = axes2[0]
    cur = curve[curve["overlap"] == 0]
    over = curve[curve["overlap"] > 0]
    ax.plot(cur["k"], cur["r"], color=style.SERIES[0], marker="o", ms=3, label="observed r(k)")
    style.band(ax, cur["k"], cur["r_lo"], cur["r_hi"], style.SERIES[0])
    if len(over):
        ax.plot(over["k"], over["r"], color=style.SERIES[0], marker="o", ms=3, mfc="white", lw=0.8,
                label="overlaps reference")
    ax.plot(curve["k"], curve["sb_prediction"], color=style.TRUTH, ls="--", lw=0.9, label="Spearman-Brown, planted ρ")
    ax.set_xlabel("sessions averaged (k)")
    ax.set_ylabel("r with reference half")
    ax.set_title(f"Reliability curve, ρ = {curve['rho_true'].iloc[0]:.2f}")
    ax.legend(loc="lower right", fontsize=5.5)

    ok = PL.dropna(subset=["rho"])
    ax = axes2[1]
    ax.errorbar(ok["rho_true"], ok["rho"], yerr=C.yerr(ok["rho"], ok["rho_lo"], ok["rho_hi"]), fmt="o",
                ms=2.5, color=style.SERIES[0], elinewidth=0.4, alpha=0.35)
    style.identity(ax, 0, 1)
    ax.set_xlabel("planted single-session ρ")
    ax.set_ylabel("planner ρ (split band)")
    ax.set_title("Single-session reliability")

    ax = axes2[2]
    kk = ok[np.isfinite(ok["k_needed"]) & np.isfinite(ok["k_true"])]
    ax.errorbar(kk["k_true"], kk["k_needed"], yerr=C.yerr(kk["k_needed"], kk["k_lo"], kk["k_hi"]),
                fmt="o", ms=2.5, color=style.SERIES[0], elinewidth=0.4, alpha=0.35)
    ax.set_xscale("log")
    ax.set_yscale("log")
    hi = max(kk["k_true"].max(), kk["k_hi"].replace(np.inf, np.nan).max()) * 1.2
    style.identity(ax, 1, hi)
    ax.axhspan(30, hi, color=style.REFUSED, alpha=0.4, lw=0, zorder=0)
    ax.text(1.15, hi / 1.1, "beyond the 30 sessions observed", fontsize=5.5, color=style.INK_SECONDARY, va="top")
    ax.set_xlabel("planted sessions for R = 0.8")
    ax.set_ylabel("planner k* (split band)")
    ax.set_title("Session planner")

    ax = axes[5]
    for j, a in enumerate(DEP_A):
        q = DEP[DEP.a == a].groupby("L")
        x = q["Rc"].mean().index.to_numpy()
        ax.plot(x, q["Rc"].mean(), color=style.SERIES[j], marker="o", ms=3, label=f"estimated, artefact {a}")
        style.band(ax, x, q["Rc"].quantile(0.05), q["Rc"].quantile(0.95), style.SERIES[j])
        ax.plot(x, q["Rc_true"].mean(), color=style.SERIES[j], ls="--", lw=0.9)
    ax.plot([], [], color=style.TRUTH, ls="--", lw=0.9, label="true for neural change")
    ax.set_xticks(DEP_L)
    ax.set_xlabel("residual correlation length L (mm)")
    ax.set_ylabel("R$_c$ of the 31-channel average")
    ax.set_title("Dependent channels")
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower left", fontsize=5.2)

    ax = axes[6]
    q = DEP[DEP.a == 0].groupby("L")["k_eff"].mean()
    ax.bar(np.arange(len(q)), q.to_numpy(), color=style.SERIES[0], width=0.6)
    for x, v in enumerate(q.to_numpy()):
        ax.text(x, v + 0.6, f"{v:.1f}", ha="center", fontsize=5.8)
    ax.set_xticks(np.arange(len(q)), [f"{int(L)}" for L in q.index])
    ax.set_xlabel("residual correlation length L (mm)")
    ax.set_ylabel("effective independent channels")
    ax.set_title("31 channels are fewer")
    axes[7].axis("off")
    style.label_panels(axes[:7])
    ctx.figure(fig, NAME)
    style.label_panels(axes2)
    ctx.figure(fig2, f"{NAME}_planning")


def replot(results: Path, figures: Path) -> None:
    """Redraw both figures from the saved tables, without rerunning the simulations."""
    from types import SimpleNamespace
    t = {k: pd.read_csv(results / f"e02_{k}.csv")
         for k in ("dissociation", "recovery", "precision", "planner", "curve", "dependence")}
    ctx = SimpleNamespace(figure=lambda fig, name: style.save(fig, name, figures))
    plot(ctx, t["dissociation"], t["recovery"], t["precision"], t["planner"], t["curve"], t["dependence"])


if __name__ == "__main__":
    C.main(__import__(__name__))
