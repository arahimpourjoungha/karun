"""E9. Multimodal alignment: the rule that reduces a stream to one value per session matters.

Design
------
Demo-preset studies (:func:`precisionwear.simulate.demo_config`, 8 people x 12
sessions, wristband minute data on session days) are aligned with
:func:`precisionwear.align.align` under each measure's correct rule and under
the plausible wrong ones, chiefly *one window for everything* (the two-hour
pre-session window) and *one statistic for everything* (a mean):

=============  ======================  =========================================
stream         package default         alternatives
=============  ======================  =========================================
SleepMinutes   previous_night          presession, previous_day
HRV_RMSSD      previous_night          presession, previous_day
Steps          daily_sum               presession (2 h total), same-day mean of a
                                       stream not catalogued as a count
HeartRate      presession              same_day_mean, during
EMA stressed   nearest                 presession, same_day_mean
=============  ======================  =========================================

Truth comes from the simulator: the minutes asleep and RMSSD of the night
ending on the session morning (``SimulatedStudy.wristband[...].nights``), the
step total of the session day (minute data), and the planted latent
within-person stress state of the session day (``truth.visits``). Per rule:
coverage (sessions given a value), error against the true value, and the
within-person (repeated-measures) correlation with the planted quantity.

The simulator holds each latent state constant over a calendar day, so for
heart rate and momentary EMA a whole-day mean is the best possible estimate
of the day's state and beats the short default windows; the default windows
are chosen for states that move within a day, which this generative model
does not contain. That comparison is reported as it comes out.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from wnirs.analysis import rmcorr

import _common as C
from _common import style

NAME = "e09_alignment"
TITLE = "Alignment rules"
OUTPUTS = {
    "e09_alignment.pdf/.png": "Figure E9: coverage per measure x rule, sleep aligned vs true, steps relative to the "
                              "true daily total, within-person correlation with the planted quantity.",
    "e09_rules.csv": "Per seed x measure x rule: package-default flag, coverage, MAE and median ratio to the true value, "
                     "within-person r with the planted reference, reference name.",
    "e09_sleep_pairs.csv": "Per session (all seeds): rule, aligned and true minutes asleep.",
}

RULES = {
    "SleepMinutes": ("previous_night", ["presession", "previous_day"]),
    "HRV_RMSSD": ("previous_night", ["presession", "previous_day"]),
    "Steps": ("daily_sum", ["presession", "mean, uncatalogued"]),
    "HeartRate": ("presession", ["same_day_mean", "during"]),
    "stressed": ("nearest", ["presession", "same_day_mean"]),
}


def one(seed: int) -> tuple[list[dict], pd.DataFrame]:
    from precisionwear.align import align
    from precisionwear.simulate import demo_config, simulate_study
    cfg = demo_config(n_subjects=8, n_sessions=12, tasks=("NBack",), seed=seed)
    cfg.brain.eeg = False
    sim = simulate_study(cfg)
    st = sim.study
    sess = st.sessions.drop_duplicates(["subject", "session"])[["subject", "session", "start"]].copy()
    sess["date"] = sess["start"].dt.normalize()
    nights = pd.concat([w.nights.assign(subject=s) for s, w in sim.wristband.items()])
    nights["date"] = pd.to_datetime(nights["date"]).dt.normalize()
    mins = pd.concat([w.minutes.assign(subject=s) for s, w in sim.wristband.items()])
    steps = (mins.assign(date=mins["timestamp"].dt.normalize()).groupby(["subject", "date"])["steps"].sum()
             .rename("true_steps").reset_index())
    T = (sess.merge(nights[["subject", "date", "minutes_asleep", "rmssd"]], on=["subject", "date"], how="left")
         .merge(steps, on=["subject", "date"], how="left")
         .merge(sim.truth.visits[["subject", "session", "stress_z", "energy_z"]].astype({"session": str}),
                on=["subject", "session"], how="left"))
    reference = {"SleepMinutes": ("minutes_asleep", "true minutes asleep"), "HRV_RMSSD": ("rmssd", "true RMSSD"),
                 "Steps": ("true_steps", "true daily steps"), "HeartRate": ("stress_z", "planted stress state"),
                 "stressed": ("stress_z", "planted stress state")}
    streams = st.streams
    generic = streams[streams["measure"] == "Steps"].assign(measure="StepsUncatalogued")
    rows, pairs = [], []
    for measure, (good, bad) in RULES.items():
        for rule in [good, *bad]:
            data, name = streams, measure
            if rule == "mean, uncatalogued":
                data, name, rule_id = generic, "StepsUncatalogued", "same_day_mean"
            else:
                rule_id = rule
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                a = align(data, st.sessions, rules={name: rule_id}, measures=[name])
            f = a.features.rename(columns={"value": "aligned"})[["subject", "session", "aligned"]]
            M = T.merge(f, on=["subject", "session"], how="left")
            col, refname = reference[measure]
            ok = M["aligned"].notna() & M[col].notna()
            row = dict(seed=seed, measure=measure, rule=rule, default=rule == good,
                       coverage=float(M["aligned"].notna().mean()), reference=refname)
            if ok.sum() >= 3:
                q = M[ok]
                if col != "stress_z":
                    row |= dict(mae=float((q["aligned"] - q[col]).abs().mean()),
                                ratio=float((q["aligned"] / q[col].replace(0, np.nan)).median()))
                rc = rmcorr(q["aligned"].to_numpy(float), q[col].to_numpy(float), q["subject"].to_numpy())
                row |= dict(r_within=rc.r, n=int(ok.sum()))
            rows.append(row)
            if measure == "SleepMinutes":
                pairs.append(M.assign(rule=rule, seed=seed)[["seed", "subject", "session", "rule", "aligned",
                                                            "minutes_asleep"]])
    return rows, pd.concat(pairs, ignore_index=True)


def run(ctx: C.Context) -> dict:
    out = ctx.map(one, list(range(ctx.n(24, 2))))
    R = pd.DataFrame([r for rows, _ in out for r in rows])
    P = pd.concat([p for _, p in out], ignore_index=True)
    ctx.table(R, "e09_rules")
    ctx.table(P, "e09_sleep_pairs")
    plot(ctx, R, P)
    g = R.groupby(["measure", "rule"])
    summ = {}
    for (m, rule), q in g:
        summ.setdefault(m, {})[rule] = {"coverage": C.r4(q["coverage"].mean()),
                                        "r_within": C.r4(q["r_within"].mean()) if "r_within" in q else None,
                                        **({"mae": C.r4(q["mae"].mean()), "median_ratio": C.r4(q["ratio"].median())}
                                           if q["mae"].notna().any() else {})}
    return {"by_measure_and_rule": summ, "reference": {m: R[R.measure == m]["reference"].iloc[0] for m in RULES}}


def plot(ctx, R, P) -> None:
    fig, axes = style.figure(1, 4, height=2.6)
    measures = list(RULES)
    ax = axes[0]
    for i, m in enumerate(measures):
        good, bad = RULES[m]
        for j, rule in enumerate([good, *bad]):
            q = R[(R.measure == m) & (R.rule == rule)]["coverage"]
            ax.barh(i + (j - 1) * 0.27, q.mean(), height=0.25, color=style.SERIES[j], xerr=q.std(),
                    error_kw=dict(lw=0.6, ecolor=style.INK))
            ax.text(0.02, i + (j - 1) * 0.27, rule.replace("_", " "), va="center", fontsize=4.8,
                    color="white" if q.mean() > 0.35 else style.INK)
    ax.set_yticks(range(len(measures)), measures)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("sessions given a value")
    ax.set_title("Coverage")
    ax.grid(axis="y", visible=False)

    ax = axes[1]
    for j, rule in enumerate(["previous_night", "presession", "previous_day"]):
        q = P[P["rule"] == rule].dropna()
        if len(q):
            ax.scatter(q["minutes_asleep"], q["aligned"], s=4, alpha=0.6 if j < 2 else 0.25, lw=0,
                       color=style.SERIES[j], zorder=3 - j,
                       label=f"{rule.replace('_', ' ')} (n = {len(q)})")
        else:
            ax.scatter([], [], color=style.SERIES[j], label=f"{rule.replace('_', ' ')}: no value")
    style.identity(ax, 150, 720)
    ax.set_xlabel("true minutes asleep, previous night")
    ax.set_ylabel("aligned value")
    ax.set_title("Sleep")
    ax.legend(loc="upper left", fontsize=5.2, markerscale=2)

    ax = axes[2]
    good, bad = RULES["Steps"]
    for j, rule in enumerate([good, *bad]):
        q = R[(R.measure == "Steps") & (R.rule == rule)]["ratio"].dropna()
        ax.scatter(np.full(q.size, j) + np.random.default_rng(j).uniform(-0.12, 0.12, q.size), q, s=8,
                   color=style.SERIES[j], alpha=0.7, lw=0)
    ax.axhline(1, color=style.TRUTH, ls="--", lw=0.8)
    ax.set_yscale("log")
    ax.set_xticks(range(3), ["daily\nsum", "2 h\nbefore", "mean of\nuncatal.\nstream"], fontsize=5.8)
    ax.set_ylabel("aligned / true daily steps (median)")
    ax.set_title("Steps")

    ax = axes[3]
    valid = [m for m in measures if m != "Steps"]
    for i, m in enumerate(valid):
        good, bad = RULES[m]
        for j, rule in enumerate([good, *bad]):
            sel = R[(R.measure == m) & (R.rule == rule)]
            q = sel["r_within"].dropna()
            if not len(q):
                continue
            ci = C.mean_ci(q)
            y = i + (j - 1) * 0.25
            sparse = sel["coverage"].mean() < 0.2
            ax.errorbar(ci["mean"], y, xerr=C.yerr(ci["mean"], ci["lo"], ci["hi"]).reshape(2, 1),
                        color=style.SERIES[j], marker="o", ms=3.5, lw=0, elinewidth=1,
                        mfc="white" if sparse else style.SERIES[j])
            if sparse:
                ax.text(ci["mean"] - 0.05, y, f"{100 * sel['coverage'].mean():.0f}% of sessions", fontsize=5,
                        ha="right", va="center", color=style.INK_SECONDARY)
    ax.set_yticks(range(len(valid)), [f"{m}\nvs {R[R.measure == m]['reference'].iloc[0].replace('planted ', '')}"
                                      for m in valid], fontsize=5.5)
    ax.invert_yaxis()
    ax.axvline(0, color=style.INK_MUTED, lw=0.6)
    ax.set_xlim(-0.2, 1.05)
    ax.set_xlabel("within-person r with planted value")
    ax.set_title("Validity of the aligned value")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=style.SERIES[j], marker="o", lw=0, ms=3.5, label=lab)
                       for j, lab in enumerate(["package default", "alternative 1", "alternative 2"])],
              loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=5.2, handletextpad=0.1,
              columnspacing=0.6)
    style.label_panels(axes)
    ctx.figure(fig, NAME)


if __name__ == "__main__":
    C.main(__import__(__name__))
