"""CONSORT-style participant and session flow of a dense-sampled study.

A clinical report of a trial starts with its flow diagram (CONSORT 2010;
Schulz, Altman & Moher 2010, BMJ 340:c332): how many people were enrolled
and allocated, and how many were analysed. In a dense-sampled study the
unit that drops out is mostly the *session*, not the person, and it drops
out per modality: a person attends 20 sessions, the fNIRS cap fails quality
control in 3 of them, EMA was not answered on 5 of the days. The numbers a
reader needs are therefore counts of usable sessions per person, phase and
modality, alongside the people who reached each analysis's minimum.

:func:`study_flow` follows every scheduled session through four stages:

scheduled   a row in ``study.sessions`` (the planned or attended occasions)
recorded    the session has data of the modality: a feature or a map, or,
            for a stream-only modality (EMA, wristband before alignment), an
            observation on the session's calendar day
usable      recorded and passing ``qc`` (all recorded sessions when no QC is given)
analysed    the person meets an analysis's design-gate minimum on usable sessions
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from ..core import Study
from .gate import check
from .shape import DataShape, arms_of, session_table

QCRule = tuple[str, float] | Callable[[pd.DataFrame], bool]
QC = pd.DataFrame | Mapping[str, QCRule] | None


@dataclass
class StudyFlow:
    """Result of :func:`study_flow`.

    Attributes
    ----------
    sessions : DataFrame
        One row per subject x session x modality: subject, arm, session,
        phase, modality, recorded, usable, reason (why not usable; '' when usable).
    table : DataFrame
        stage, arm, phase, modality, participants, sessions: the counts the
        flow diagram shows (``modality`` is 'any' for stages before the
        modality split, ``phase`` 'all' for whole-person stages).
    per_participant : DataFrame
        subject, arm, scheduled, then ``<modality>_<phase>`` usable-session
        counts: the table a clinical abstract needs.
    analyses : DataFrame
        analysis, modality, ok, participants (eligible), reason.
    """
    sessions: pd.DataFrame
    table: pd.DataFrame
    per_participant: pd.DataFrame
    analyses: pd.DataFrame

    def plot(self, *, width: float | None = None):
        """A CONSORT-style box-and-arrow diagram; returns the matplotlib figure."""
        return _plot(self, width)


def _recorded(study: Study, S: pd.DataFrame, modalities: Sequence[str]) -> pd.DataFrame:
    """subject, session, modality, recorded for every scheduled session x modality."""
    have = []
    f = study.features
    if len(f):
        ok = f[np.isfinite(f["value"].to_numpy(float))]
        have.append(ok[["subject", "session", "modality"]])
    for (mod, _, _), maps in study.maps.items():
        have.append(pd.DataFrame({"subject": [str(m.subject) for m in maps],
                                  "session": [str(m.session) for m in maps], "modality": mod}))
    H = pd.concat(have, ignore_index=True).drop_duplicates() if have else \
        pd.DataFrame(columns=["subject", "session", "modality"])
    st = study.streams
    feature_mods = set(H["modality"])
    if len(st) and "start" in S:
        days = st.assign(day=st["timestamp"].dt.normalize())[["subject", "modality", "day"]].drop_duplicates()
        days = days[~days["modality"].isin(feature_mods)]
        sday = S[["subject", "session", "start"]].assign(day=pd.to_datetime(S["start"]).dt.normalize())
        H = pd.concat([H, sday.merge(days, on=["subject", "day"])[["subject", "session", "modality"]]],
                      ignore_index=True).drop_duplicates()
    grid = S[["subject", "session"]].merge(pd.DataFrame({"modality": list(modalities)}), how="cross")
    out = grid.merge(H.assign(recorded=True), on=["subject", "session", "modality"], how="left")
    out["recorded"] = out["recorded"].fillna(False).astype(bool)
    return out


def _apply_qc(study: Study, R: pd.DataFrame, qc: QC) -> pd.DataFrame:
    R = R.assign(usable=R["recorded"], reason=np.where(R["recorded"], "", "not recorded"))
    if qc is None:
        return R
    if isinstance(qc, pd.DataFrame):
        Q = qc.astype({"subject": str, "session": str}).rename(columns={"usable": "_qc"})
        cols = ["subject", "session", "modality", "_qc"] + (["reason"] if "reason" in Q else [])
        R = R.merge(Q[cols].rename(columns={"reason": "_why"}), on=["subject", "session", "modality"], how="left")
        fail = R["recorded"] & R["_qc"].eq(False)
        why = R["_why"] if "_why" in R else pd.Series("failed QC", index=R.index)
        R.loc[fail, "reason"] = why[fail].fillna("failed QC").replace("", "failed QC")
        R.loc[fail, "usable"] = False
        return R.drop(columns=[c for c in ("_qc", "_why") if c in R])
    f = study.features
    for mod, rule in qc.items():
        F = f[f["modality"] == mod]
        if isinstance(rule, tuple):
            measure, lo = rule
            v = F[F["measure"] == measure].groupby(["subject", "session"])["value"].mean()
            passed = v >= lo
            label = f"{measure} < {lo:g}"
        else:
            passed = pd.Series({k: bool(rule(q)) for k, q in F.groupby(["subject", "session"])}, dtype=object)
            label = "failed QC"
        idx = pd.MultiIndex.from_frame(R[["subject", "session"]])
        ok = pd.Series(passed.reindex(idx).to_numpy(), index=R.index)
        fail = (R["modality"] == mod) & R["recorded"] & ~ok.fillna(False).astype(bool)
        R.loc[fail, "usable"] = False
        R.loc[fail, "reason"] = label
    return R


def study_flow(study: Study, qc: QC = None, *, modalities: Sequence[str] | None = None,
               analyses: Sequence[str] | Mapping[str, str | None] = ()) -> StudyFlow:
    """Participants and sessions from enrolment to analysis, per arm, phase and modality.

    Parameters
    ----------
    study : Study
        ``participants`` (with ``group`` as the arm), ``sessions`` (with
        ``phase``), features, maps and streams.
    qc : DataFrame or mapping, optional
        Which recorded sessions are usable. A DataFrame with subject,
        session, modality, usable (and optionally reason); or a mapping
        modality -> ``(measure, minimum)`` (usable when that session feature
        reaches the minimum, e.g. ``{"fnirs": ("usable_fraction", 0.7)}``) or
        modality -> callable taking the session's features of that modality
        and returning a bool.
    modalities : sequence of str, optional
        Default: every modality with features, maps or streams.
    analyses : sequence of str or mapping
        Design-gate analysis names (:data:`~precisionwear.design.CATALOGUE`),
        optionally mapped to the modality whose usable sessions they use;
        each is checked on the usable sessions only.

    Returns
    -------
    StudyFlow
    """
    S = session_table(study)
    if len(study.sessions):
        st = study.sessions.drop_duplicates(["subject", "session"])[["subject", "session", "start"]]
        S = S.drop(columns="start").merge(st, on=["subject", "session"], how="left")
    if not len(S):
        raise ValueError("The study has no sessions to follow.")
    if modalities is None:
        found = set(study.features["modality"]) | {k[0] for k in study.maps} | set(study.streams["modality"])
        modalities = sorted(map(str, found))
    S["arm"] = S["arm"].replace("", "unassigned")
    S["phase"] = S["phase"].astype(object).where(S["phase"].notna(), "unlabelled").astype(str)
    R = _apply_qc(study, _recorded(study, S, modalities), qc)
    R = R.merge(S[["subject", "session", "arm", "phase", "order"]], on=["subject", "session"], how="left")
    R = R[["subject", "arm", "session", "phase", "modality", "recorded", "usable", "reason", "order"]]

    enrolled = sorted(set(map(str, study.participants["subject"])) | set(S["subject"]))
    arm_of = arms_of(study)
    arms = pd.Series({s: arm_of.get(s, "unassigned") for s in enrolled})
    rows = [dict(stage="enrolled", arm="all", phase="all", modality="any", participants=len(enrolled),
                 sessions=len(S))]
    for a, subj in arms.groupby(arms):
        rows.append(dict(stage="allocated", arm=a, phase="all", modality="any", participants=len(subj),
                         sessions=int(S["arm"].eq(a).sum())))
    for (a, ph), q in S.groupby(["arm", "phase"], sort=True):
        rows.append(dict(stage="scheduled", arm=a, phase=ph, modality="any", participants=q["subject"].nunique(),
                         sessions=len(q)))
    for stage in ("recorded", "usable"):
        for (a, ph, mod), q in R[R[stage]].groupby(["arm", "phase", "modality"], sort=True):
            rows.append(dict(stage=stage, arm=a, phase=ph, modality=mod, participants=q["subject"].nunique(),
                             sessions=len(q)))
    amap = dict(analyses) if isinstance(analyses, Mapping) else {a: None for a in analyses}
    an_rows = []
    for name, mod in amap.items():
        U = R[R["usable"] & (R["modality"].eq(mod) if mod else True)].drop_duplicates(["subject", "session"])
        U = U.merge(S[["subject", "session"]], on=["subject", "session"])
        if not len(U):
            an_rows.append(dict(analysis=name, modality=mod or "any", ok=False, participants=0,
                                reason="no usable sessions"))
            continue
        c = check(study, name, shape=DataShape.from_table(U))
        an_rows.append(dict(analysis=name, modality=mod or "any", ok=c.ok, participants=len(c.eligible),
                            reason=c.reason))
        rows.append(dict(stage=f"analysed: {name}", arm="all", phase="all", modality=mod or "any",
                         participants=len(c.eligible) if c.ok else 0,
                         sessions=int(U["subject"].isin(c.eligible).sum()) if c.ok else 0))
    P = (R[R["usable"]].groupby(["subject", "modality", "phase"]).size()
         .unstack(["modality", "phase"], fill_value=0))
    P.columns = [f"{m}_{p}" for m, p in P.columns]
    per = pd.DataFrame({"subject": enrolled, "arm": arms.reindex(enrolled).to_numpy()})
    per["scheduled"] = per["subject"].map(S.groupby("subject").size()).fillna(0).astype(int)
    per = per.merge(P.reset_index(), on="subject", how="left")
    cnt = [c for c in per if c not in ("subject", "arm", "scheduled")]
    per[cnt] = per[cnt].fillna(0).astype(int)
    per = per[["subject", "arm", "scheduled", *sorted(cnt)]]
    return StudyFlow(R.drop(columns="order"), pd.DataFrame(rows), per,
                     pd.DataFrame(an_rows, columns=["analysis", "modality", "ok", "participants", "reason"]))


def _plot(flow: StudyFlow, width: float | None):
    import matplotlib.pyplot as plt
    from ..viz import style
    style.use()
    T = flow.table
    arms = T.loc[T["stage"] == "allocated", "arm"].tolist()
    width = width or style.WIDTH
    n_an = int(T["stage"].str.startswith("analysed").sum())
    fig = plt.figure(figsize=(width, 4.6 + 0.25 * n_an))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.1, 1.02)
    box = dict(boxstyle="round,pad=0.4", fc=style.SURFACE, ec=style.INK_MUTED, lw=0.7)

    def put(x, y, text):
        return ax.text(x, y, text, ha="center", va="center", fontsize=6.5, bbox=box, color=style.INK)

    def arrow(parent, child):
        ax.annotate("", xy=(0.5, 1.0), xycoords=child, xytext=(0.5, 0.0), textcoords=parent,
                    arrowprops=dict(arrowstyle="-|>", color=style.INK_MUTED, lw=0.7, shrinkA=5, shrinkB=5))

    e = T[T["stage"] == "enrolled"].iloc[0]
    top = put(0.5, 0.95, f"Enrolled\n{e.participants} participants, {e.sessions} sessions scheduled")
    xs = np.linspace(0.5 / len(arms), 1 - 0.5 / len(arms), len(arms)) if arms else []
    levels = (0.80, 0.62, 0.40, 0.17)
    an = T[T["stage"].str.startswith("analysed")]
    bottom = None
    if len(an):
        txt = "\n".join(f"{r.stage.split(': ', 1)[1]} ({r.modality}): {r.participants} participants"
                        for r in an.itertuples())
        bottom = put(0.5, -0.02, "Analysed\n" + txt)
    for x, a in zip(xs, arms):
        al = T[(T["stage"] == "allocated") & (T["arm"] == a)].iloc[0]
        chain = [put(x, levels[0], f"Arm: {a}\n{al.participants} participants")]
        sc = T[(T["stage"] == "scheduled") & (T["arm"] == a)]
        chain.append(put(x, levels[1], "Sessions scheduled\n"
                         + "\n".join(f"{r.phase}: {r.sessions}" for r in sc.itertuples())))
        for stage, y in (("recorded", levels[2]), ("usable", levels[3])):
            q = T[(T["stage"] == stage) & (T["arm"] == a)]
            lines = [f"{m}: " + ", ".join(f"{r.phase} {r.sessions}" for r in g.itertuples())
                     for m, g in q.groupby("modality", sort=True)]
            label = "Recorded (sessions)" if stage == "recorded" else "Usable after QC (sessions)"
            chain.append(put(x, y, f"{label}\n" + "\n".join(lines or ["none"])))
        for parent, child in zip([top, *chain], [*chain, bottom] if bottom is not None else chain):
            arrow(parent, child)
    return fig
