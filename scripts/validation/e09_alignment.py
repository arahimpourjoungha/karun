"""E9. Multimodal alignment: the rule that reduces a stream to one value per session matters.

Design
------
Demo-preset studies (:func:`karun.simulate.demo_config`, 8 people x 12
sessions, wristband minute data on session days) are aligned with
:func:`karun.align.align` under each measure's correct rule and under
the plausible wrong ones, chiefly *one window for everything* (the two-hour
pre-session window) and *one statistic for everything* (a mean):

=============  ======================  =========================================
stream         package default         alternatives
=============  ======================  =========================================
SleepMinutes   previous_night          presession, previous_day
HRV_RMSSD      previous_night          presession, previous_day
Steps          daily_sum               presession (2 h total), same-day mean of a
                                       stream not catalogued as a count
HeartRate      during                  presession, same_day_mean
EMA stressed   nearest                 presession, same_day_mean
=============  ======================  =========================================

Truth comes from the simulator: the minutes asleep and RMSSD of the night
ending on the session morning (``SimulatedStudy.wristband[...].nights``), the
step total of the session day (minute data), and the planted latent
within-person stress state of the session day (``truth.visits``). Per rule:
coverage (sessions given a value), error against the true value, and the
within-person (repeated-measures) correlation with the planted quantity.

By default the simulator holds each latent state constant over a calendar
day, so for heart rate and momentary EMA a whole-day mean is the best possible
estimate of the day's state and beats the short windows.

Part 2 adds within-day variation (``StateConfig.intraday_sd``: an
Ornstein-Uhlenbeck deviation in units of the day-to-day within-person SD,
time constant 90 or 360 minutes) and asks which rule best tracks the stress
state *at the session's start*. Heart rate (during, pre-session, same-day
mean) and the EMA stress item (nearest prompt, pre-session, same-day mean)
are aligned in demo studies over a grid of within-day SDs, and each rule's
within-person correlation with the planted momentary state is recorded.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from matplotlib.ticker import NullLocator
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
    "e09_intraday.pdf/.png": "Figure E9b: within-person r of each heart-rate and EMA rule with the stress state at "
                             "session start, against the size of within-day variation, for two time constants.",
    "e09_intraday.csv": "Per seed x within-day SD x time constant x measure x rule: coverage and within-person r with "
                        "the state at session start and with the day's state.",
}

INTRADAY_SD = (0.0, 0.5, 1.0, 2.0, 4.0)
INTRADAY_TAU = (90.0, 360.0)
INTRADAY_RULES = {"HeartRate": ("during", "presession", "same_day_mean"),
                  "stressed": ("nearest", "presession", "same_day_mean")}

RULES = {
    "SleepMinutes": ("previous_night", ["presession", "previous_day"]),
    "HRV_RMSSD": ("previous_night", ["presession", "previous_day"]),
    "Steps": ("daily_sum", ["presession", "mean, uncatalogued"]),
    "HeartRate": ("during", ["presession", "same_day_mean"]),
    "stressed": ("nearest", ["presession", "same_day_mean"]),
}


def one(seed: int) -> tuple[list[dict], pd.DataFrame]:
    from karun.align import align
    from karun.simulate import demo_config, simulate_study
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


def one_intraday(item: tuple[int, float, float]) -> list[dict]:
    from karun.align import align
    from karun.simulate import demo_config, simulate_study
    seed, sd, tau = item
    cfg = demo_config(n_subjects=8, n_sessions=12, tasks=("NBack",), seed=seed)
    cfg.brain.eeg = False
    cfg.states.intraday_sd, cfg.states.intraday_minutes = sd, tau
    sim = simulate_study(cfg)
    st = sim.study
    V = sim.truth.visits.astype({"session": str})
    if "stress_z_now" not in V:
        V["stress_z_now"] = V["stress_z"]
    rows = []
    for measure, rules in INTRADAY_RULES.items():
        for rule in rules:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                a = align(st.streams, st.sessions, rules={measure: rule}, measures=[measure]).features
            M = V.merge(a[["subject", "session", "value"]], on=["subject", "session"], how="left")
            ok = M["value"].notna()
            row = dict(seed=seed, intraday_sd=sd, tau_minutes=tau, measure=measure, rule=rule,
                       default=rule == RULES[measure][0], coverage=float(ok.mean()))
            if ok.sum() >= 3:
                q = M[ok]
                for ref, name in (("stress_z_now", "r_now"), ("stress_z", "r_day")):
                    row[name] = rmcorr(q["value"].to_numpy(float), q[ref].to_numpy(float), q["subject"].to_numpy()).r
            rows.append(row)
    return rows


def run_intraday(ctx: C.Context) -> dict:
    items = [(seed, sd, tau) for tau in INTRADAY_TAU for sd in INTRADAY_SD for seed in range(ctx.n(12, 1))]
    D = pd.DataFrame([r for rows in ctx.map(one_intraday, items) for r in rows])
    ctx.table(D, "e09_intraday")
    plot_intraday(ctx, D)
    out = {}
    for (tau, measure, sd, rule), q in D.groupby(["tau_minutes", "measure", "intraday_sd", "rule"]):
        out.setdefault(f"tau{int(tau)}", {}).setdefault(measure, {}).setdefault(f"sd{sd:g}", {})[rule] = \
            C.r4(q["r_now"].mean())
    return out


def plot_intraday(ctx, D) -> None:
    fig, axes = style.figure(2, 2, height=4.6, sharey=True)
    panels = [(m, tau) for m in INTRADAY_RULES for tau in INTRADAY_TAU]
    names = {"HeartRate": "Heart rate", "stressed": "EMA stress item"}
    for k, (ax, (m, tau)) in enumerate(zip(axes, panels)):
        for j, rule in enumerate(INTRADAY_RULES[m]):
            q = D[(D.measure == m) & (D.tau_minutes == tau) & (D.rule == rule)].groupby("intraday_sd")["r_now"]
            mu, se = q.mean(), q.std() / np.sqrt(q.count())
            ax.errorbar(mu.index, mu, yerr=1.96 * se.fillna(0), color=style.SERIES[j], marker="o", ms=4, lw=1.4,
                        elinewidth=0.9, label=_RULE_LABEL.get(rule, rule) + (" (default)" if rule == RULES[m][0] else ""))
        ax.set_xscale("symlog", linthresh=0.5)
        ax.set_xticks(INTRADAY_SD, [f"{v:g}" for v in INTRADAY_SD])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_ylim(0, 1)
        ax.set_title(f"{names[m]}, within-day time constant {int(tau)} min")
        if k >= 2:
            ax.set_xlabel("within-day SD / day-to-day SD")
        if k % 2 == 0:
            ax.set_ylabel("within-person r with the\nstress state at session start")
            ax.legend(loc="lower left")
    style.label_panels(axes)
    ctx.figure(fig, "e09_intraday")


def run(ctx: C.Context) -> dict:
    summary = run_constant(ctx)
    summary["intraday"] = run_intraday(ctx)
    return summary


def run_constant(ctx: C.Context) -> dict:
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


def _rows(measures):
    """y positions: a header row per measure, then one row per rule (default first)."""
    rows, y = [], 0.0
    for m in measures:
        rows.append((y, m, None)); y += 0.9
        good, bad = RULES[m]
        for rule in [good, *bad]:
            rows.append((y, m, rule)); y += 1.0
        y += 0.35
    return rows


def _rule_axis(ax, rows, x0):
    """Rule names as tick labels, measure names as bold headers."""
    ticks = [(y, r) for y, _, r in rows if r is not None]
    ax.set_yticks([y for y, _ in ticks], [_RULE_LABEL.get(r, r.replace("_", " ")) for _, r in ticks])
    for y, m, r in rows:
        if r is None:
            ax.text(-0.02, y, _MEASURE_LABEL[m], transform=ax.get_yaxis_transform(), ha="right", va="center",
                    fontsize=7, fontweight="bold", color=style.INK)
    ax.set_ylim(rows[-1][0] + 0.7, rows[0][0] - 0.6)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)


_MEASURE_LABEL = {"SleepMinutes": "Sleep (min)", "HRV_RMSSD": "HRV (RMSSD)", "Steps": "Steps",
                  "HeartRate": "Heart rate", "stressed": "EMA stressed"}
_RULE_LABEL = {"mean, uncatalogued": "mean (uncatalogued)", "presession": "pre-session",
               "same_day_mean": "same-day mean", "previous_night": "previous night", "previous_day": "previous day",
               "daily_sum": "daily sum"}


def _colour(m, rule):
    return style.SERIES[0] if rule == RULES[m][0] else style.INK_MUTED


def plot(ctx, R, P) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    style.use()
    fig = plt.figure(figsize=(style.WIDTH, 6.4), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], width_ratios=[1, 1])
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1]),
            fig.add_subplot(gs[0, 1])]
    measures = list(RULES)

    ax = axes[0]
    rows = _rows(measures)
    for y, m, rule in rows:
        if rule is None:
            continue
        q = R[(R.measure == m) & (R.rule == rule)]["coverage"]
        ax.barh(y, q.mean(), height=0.72, color=_colour(m, rule), alpha=1 if rule == RULES[m][0] else 0.55)
        ax.text(min(q.mean(), 1) + 0.02, y, f"{100 * q.mean():.0f}%", va="center", fontsize=6.3,
                color=style.INK_SECONDARY)
    _rule_axis(ax, rows, 0)
    ax.set_xlim(0, 1.18)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "25", "50", "75", "100"])
    ax.set_xlabel("sessions given a value (%)")
    ax.set_title("Coverage")

    ax = axes[1]
    for j, rule in enumerate(["previous_day", "previous_night", "presession"]):
        q = P[P["rule"] == rule].dropna()
        label = f"{_RULE_LABEL.get(rule, rule.replace('_', ' '))} (n = {len(q)})"
        colour = _colour("SleepMinutes", rule)
        if len(q):
            ax.scatter(q["minutes_asleep"], q["aligned"], s=5 if rule != "presession" else 9, lw=0,
                       alpha=0.35 if rule == "previous_day" else 0.8,
                       color=style.SERIES[1] if rule == "presession" else colour, zorder=2 + j, label=label)
    style.identity(ax, 150, 720)
    ax.set_xlabel("true minutes asleep, previous night")
    ax.set_ylabel("aligned value (min)")
    ax.set_title("Sleep: aligned against true")
    ax.legend(loc="lower right", markerscale=2, handletextpad=0.2)
    ax.set_aspect("equal")

    ax = axes[2]
    good, bad = RULES["Steps"]
    for j, rule in enumerate([good, *bad]):
        q = R[(R.measure == "Steps") & (R.rule == rule)]["ratio"].dropna()
        ax.scatter(np.full(q.size, j) + np.random.default_rng(j).uniform(-0.15, 0.15, q.size), q, s=12,
                   color=_colour("Steps", rule), alpha=0.8, lw=0)
    ax.axhline(1, color=style.TRUTH, ls="--", lw=0.8)
    ax.text(2.45, 1.25, "true total", fontsize=6.3, ha="right", va="bottom", color=style.INK_SECONDARY)
    ax.set_yscale("log")
    ax.set_xlim(-0.5, 2.5)
    ax.set_xticks(range(3), ["daily sum", "2 h before\n(total)", "mean of an\nuncatalogued\nstream"])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("aligned / true daily steps")
    ax.set_title("Steps: ratio to the daily total")

    ax = axes[3]
    valid = [m for m in measures if m != "Steps"]
    rows = _rows(valid)
    for y, m, rule in rows:
        if rule is None:
            continue
        sel = R[(R.measure == m) & (R.rule == rule)]
        q = sel["r_within"].dropna()
        if not len(q):
            continue
        ci = C.mean_ci(q)
        sparse = sel["coverage"].mean() < 0.2
        colour = _colour(m, rule)
        ax.errorbar(ci["mean"], y, xerr=C.yerr(ci["mean"], ci["lo"], ci["hi"]).reshape(2, 1), color=colour,
                    marker="o", ms=4.5, lw=0, elinewidth=1.2, mfc="white" if sparse else colour)
        if sparse:
            ax.text(ci["mean"] - 0.06, y, f"only {100 * sel['coverage'].mean():.0f}% of sessions", fontsize=6.3,
                    ha="right", va="center", color=style.INK_SECONDARY)
    _rule_axis(ax, rows, 0)
    ax.axvline(0, color=style.INK_MUTED, lw=0.6)
    ax.set_xlim(-0.1, 1.05)
    ax.set_xlabel("within-person r with the planted value")
    ax.set_title("Validity of the aligned value")
    ax.legend(handles=[Line2D([], [], color=style.SERIES[0], marker="o", lw=0, ms=4.5, label="package default"),
                       Line2D([], [], color=style.INK_MUTED, marker="o", lw=0, ms=4.5, label="alternative")],
              loc="lower left", bbox_to_anchor=(0.0, 0.0))
    style.label_panels([axes[0], axes[3], axes[1], axes[2]])
    ctx.figure(fig, NAME)


if __name__ == "__main__":
    C.main(__import__(__name__))
