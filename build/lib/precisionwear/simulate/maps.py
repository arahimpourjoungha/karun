"""Session maps (channel vectors and connectivity matrices) with planted structure."""
from __future__ import annotations

from dataclasses import dataclass, field
from importlib import resources

import numpy as np
import pandas as pd

from .config import MapEffects

COMPONENTS = ("person", "person_session", "channel", "person_channel", "error")


def fnirs_channels() -> pd.DataFrame:
    """The long channels of the wNIRS headband with their prefrontal region.

    Columns: label (``S1-D10``), S, D, hemisphere, region (``L_dlPFC``). Regions come
    from the package's MNI table; a channel the table does not cover is ``unassigned``.
    """
    with resources.as_file(resources.files("wnirs") / "data" / "wnirs_layout_full.csv") as f:
        layout = pd.read_csv(f)
    with resources.as_file(resources.files("precisionwear") / "data" / "channel_mni_pfc.csv") as f:
        mni = pd.read_csv(f)
    long = layout[layout["Type"] == 1][["S", "D"]].reset_index(drop=True)
    m = long.merge(mni.rename(columns={"SourceID": "S", "DetectorID": "D"}), on=["S", "D"], how="left")
    abbr = m["RefinedRegion"].str.extract(r"\(([^/)]+)")[0]
    region = (m["Hemisphere"] + "_" + abbr).fillna("unassigned")
    return pd.DataFrame({"label": "S" + m["S"].astype(str) + "-D" + m["D"].astype(str), "S": m["S"],
                         "D": m["D"], "hemisphere": m["Hemisphere"].fillna(""), "region": region})


def pair_labels(nodes: list[str]) -> tuple[list[str], np.ndarray, np.ndarray]:
    i, j = np.triu_indices(len(nodes), 1)
    return [f"{nodes[a]}~{nodes[b]}" for a, b in zip(i, j)], i, j


def to_matrix(values: np.ndarray, n_nodes: int) -> np.ndarray:
    """Upper-triangle vector (row-major ``triu_indices`` order) to a symmetric matrix, NaN diagonal."""
    i, j = np.triu_indices(n_nodes, 1)
    M = np.full((n_nodes, n_nodes), np.nan)
    M[i, j] = M[j, i] = values
    return M


def responsive_nodes(spec: float | tuple[str, ...], nodes: list[str], regions: list[str],
                     rng: np.random.Generator) -> np.ndarray:
    """Which nodes carry the intervention effect.

    A tuple names node labels or regions; ``"dlPFC"`` matches ``L_dlPFC`` and
    ``R_dlPFC``. A float picks that fraction of nodes at random (at least one).
    """
    n = len(nodes)
    if isinstance(spec, (int, float)) and not isinstance(spec, bool):
        k = max(1, int(round(float(spec) * n)))
        mask = np.zeros(n, bool)
        mask[rng.choice(n, k, replace=False)] = True
        return mask
    want = set(spec)
    mask = np.array([lab in want or reg in want or reg.split("_", 1)[-1] in want
                     for lab, reg in zip(nodes, regions)])
    if not mask.any():
        raise ValueError(f"responsive={spec!r} matches none of {sorted(set(regions))} or the node labels")
    return mask


@dataclass
class MapTruth:
    """Everything planted in one map family ``(modality, task, measure)``.

    ``clean`` and ``observed`` are ``(n_subjects, n_sessions, n_elements)``
    in the order of ``subjects`` and session order; matrices are stored as
    their upper triangle (``elements`` names each entry ``a~b``).

    ``variance`` gives the G-theory components two ways. ``population`` is
    the closed form of the stationary part of the model (random effects plus
    state coupling; group shifts, growth, change points and the intervention
    are excluded because they are fixed, not sampled). ``realised`` is an
    exact balanced-ANOVA decomposition of the noise-free maps actually
    generated, every effect included, plus the residual variance -- what an
    estimator fitted to this very study is aiming at. ``reliability`` gives
    Rc and R1F from each, at one element and at all ``k`` elements.
    """
    modality: str
    task: str
    measure: str
    nodes: list[str]
    elements: list[str]
    is_matrix: bool
    responsive: np.ndarray
    patterns: dict[str, np.ndarray]
    subjects: pd.DataFrame
    sessions: pd.DataFrame
    variance: pd.DataFrame
    reliability: pd.DataFrame
    clean: np.ndarray = field(repr=False)
    observed: np.ndarray = field(repr=False)

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.modality, self.task, self.measure)

    def as_map(self, values: np.ndarray) -> np.ndarray:
        return to_matrix(values, len(self.nodes)) if self.is_matrix else np.asarray(values)

    def clean_map(self, subject: str, session: str | int) -> np.ndarray:
        """The noise-free map of one subject-session, in the shape stored in the Study."""
        i = list(self.subjects["subject"]).index(str(subject))
        row = self.sessions[(self.sessions["subject"] == str(subject)) & (self.sessions["session"] == str(session))]
        if row.empty:
            raise KeyError(f"no session {session!r} for subject {subject!r}")
        return self.as_map(self.clean[i, int(row["order"].iloc[0]) - 1])


def reliability_table(var: pd.DataFrame, k: int) -> pd.DataFrame:
    """Rc and R1F at one element and at ``k`` elements, from each variance column."""
    rows = {}
    for col in var.columns:
        p, ps, pc, e = (var.loc[c, col] for c in ("person", "person_session", "person_channel", "error"))
        out = {}
        for suffix, kk in (("_single", 1), ("", k)):
            out["Rc" + suffix] = ps / (ps + e / kk) if ps + e > 0 else np.nan
            num = p + pc / kk
            out["R1F" + suffix] = num / (num + e / kk) if num + e > 0 else np.nan
        out["k"] = k
        rows[col] = out
    return pd.DataFrame(rows).T


def anova_components(Y: np.ndarray) -> dict[str, float]:
    """Balanced two-facet nested decomposition of a noise-free ``(person, session, element)`` array.

    Mean squares divided by their degrees of freedom; with no noise the
    interaction terms are the components themselves.
    """
    I, S, E = Y.shape
    m = Y.mean()
    P = Y.mean(axis=(1, 2))
    C = Y.mean(axis=(0, 1))
    PS = Y.mean(axis=2) - P[:, None]
    PC = Y.mean(axis=1) - P[:, None] - C[None, :] + m
    R = Y - P[:, None, None] - PS[:, :, None] - PC[:, None, :] - C[None, None, :] + m
    def ms(x: np.ndarray, df: int) -> float:
        return float((x ** 2).sum() / max(df, 1))

    return {"person": ms(P - m, I - 1), "person_session": ms(PS, I * (S - 1)), "channel": ms(C - m, E - 1),
            "person_channel": ms(PC, (I - 1) * (E - 1)), "error": ms(R, I * (S - 1) * (E - 1))}


def ramp_profile(order: np.ndarray, switch: float | None, delay: int, ramp: int) -> np.ndarray:
    """Fraction of the full intervention effect at each session order (0 before onset)."""
    if switch is None or pd.isna(switch):
        return np.zeros(order.shape)
    since = order - float(switch) - delay           # 0 at the first affected session
    return np.clip((since + 1) / (ramp + 1), 0, 1) * (since >= 0)


def simulate_maps(fx: MapEffects, *, modality: str, task: str, measure: str, nodes: list[str],
                  regions: list[str], is_matrix: bool, subjects: pd.DataFrame, order: np.ndarray,
                  weeks: np.ndarray, z: np.ndarray, u: np.ndarray, R_mean: np.ndarray,
                  states: tuple[str, ...], rng: np.random.Generator) -> MapTruth:
    """Generate one family of maps for every subject and session.

    Parameters
    ----------
    subjects : DataFrame
        subject, group, switch_session (NA when untreated), in study order.
    order, weeks : (I, S) arrays
        Session order (1-based) and weeks since the subject's first session.
    z : (I, S, K)
        Within-person standardised states at the coupling day of each session.
    u : (I, K)
        Trait levels in between-person SD units.
    R_mean : (K, K)
        Within-person state correlation averaged over subjects (population variance).
    """
    I, S = order.shape
    K = len(states)
    unknown = (set(fx.coupling) | set(fx.trait_coupling)) - set(states)
    if unknown:
        raise ValueError(f"{modality}/{measure}: coupling to unknown state(s) {sorted(unknown)}")
    node_resp = responsive_nodes(fx.responsive, nodes, regions, rng)
    if is_matrix:
        elements, a, b = pair_labels(nodes)
        responsive = node_resp[a] & node_resp[b]
    else:
        elements, responsive = list(nodes), node_resp
    E = len(elements)

    lam = np.array([fx.coupling.get(k, 0.0) for k in states])
    has_lam = lam != 0
    beta = np.array([fx.trait_coupling.get(k, 0.0) for k in states])
    channel = fx.mean + np.sqrt(fx.var_channel) * rng.standard_normal(E)
    w = 1.0 + fx.coupling_spatial_sd * rng.standard_normal(E) if has_lam.any() else np.ones(E)

    groups = subjects["group"].to_numpy()
    p = (np.sqrt(fx.var_person) * rng.standard_normal(I) + u @ beta
         + np.array([fx.group_shift.get(g, 0.0) for g in groups]))
    pc = np.sqrt(fx.var_person_channel) * rng.standard_normal((I, E))
    lam_i = lam + fx.coupling_sd * rng.standard_normal((I, K)) * has_lam
    growth_i = fx.growth + fx.growth_sd * rng.standard_normal(I)
    lo, hi = (int(round(f * (S - 1))) + 1 for f in fx.change_window)
    has_change = rng.random(I) < fx.change_prob
    change_at = np.where(has_change, rng.integers(max(lo, 2), max(hi, 2) + 1, I), 0)
    change_size = np.where(has_change, fx.change_size + fx.change_size_sd * rng.standard_normal(I), 0.0)
    switch = subjects["switch_session"].to_numpy(dtype=float, na_value=np.nan)
    responder = (rng.random(I) < fx.responder_rate) & np.isfinite(switch)
    effect_i = np.where(responder, fx.intervention + fx.intervention_sd * rng.standard_normal(I), 0.0)

    ps = np.sqrt(fx.var_person_session) * rng.standard_normal((I, S))
    coup = np.einsum("isk,ik->is", z, lam_i)
    grow = growth_i[:, None] * weeks
    step = change_size[:, None] * ((order >= change_at[:, None]) & has_change[:, None])
    prof = np.stack([ramp_profile(order[i], switch[i] if np.isfinite(switch[i]) else None, fx.delay, fx.ramp)
                     for i in range(I)])
    treat = effect_i[:, None] * prof

    clean = (channel[None, None, :] + p[:, None, None] + pc[:, None, :]
             + (ps + grow + step)[:, :, None] + coup[:, :, None] * w[None, None, :]
             + treat[:, :, None] * responsive[None, None, :])
    observed = clean + np.sqrt(fx.var_error) * rng.standard_normal(clean.shape)

    q = float(lam @ R_mean @ lam + fx.coupling_sd ** 2 * has_lam.sum())
    population = {"person": fx.var_person + float(beta @ beta),
                  "person_session": fx.var_person_session + q,
                  "channel": fx.var_channel, "person_channel": fx.var_person_channel,
                  "error": fx.var_error + q * (fx.coupling_spatial_sd ** 2 if has_lam.any() else 0.0)}
    realised = anova_components(clean)
    realised["error"] += fx.var_error
    variance = pd.DataFrame({"population": population, "realised": realised}).loc[list(COMPONENTS)]

    subj = pd.DataFrame({"subject": subjects["subject"].to_numpy(), "group": groups, "person": p,
                         "growth": growth_i, "change_session": np.where(has_change, change_at, np.nan),
                         "change_size": change_size, "switch_session": switch, "responder": responder,
                         "intervention": effect_i})
    for j, k in enumerate(states):
        if has_lam[j]:
            subj[f"coupling_{k}"] = lam_i[:, j]
    sess = pd.DataFrame({"subject": np.repeat(subj["subject"].to_numpy(), S),
                         "session": order.astype(int).astype(str).ravel(), "order": order.ravel(),
                         "weeks": weeks.ravel(), "person_session": ps.ravel(), "coupling": coup.ravel(),
                         "growth": grow.ravel(), "change": step.ravel(), "intervention": treat.ravel()})
    return MapTruth(modality=modality, task=task, measure=measure, nodes=list(nodes), elements=elements,
                    is_matrix=is_matrix, responsive=responsive, patterns={"channel": channel, "coupling": w},
                    subjects=subj, sessions=sess, variance=variance,
                    reliability=reliability_table(variance, E), clean=clean, observed=observed)

