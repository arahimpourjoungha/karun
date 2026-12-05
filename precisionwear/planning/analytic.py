"""Closed-form approximations to compare with (and screen ahead of) the simulations.

Multilevel phase effect (stepped-wedge design effect). With person and time
effects removed, the treatment estimate is a least-squares contrast of the
residualised treatment indicator ``r = x - x_hat``, where ``x_hat`` is the
projection of the planned schedule onto person intercepts and the time terms
(one per session for the period model, a line for the linear model; Hussey &
Hughes 2007). With residual within-person variance ``s2`` (1 in scenario
units, plus the coupling's share),

    Var_model(beta) = s2 / sum(r^2) / (1 - missing),

computed from the schedule alone. When the effect differs between people
(``treatment_sd``, non-responders) with variance ``tau2``, the estimate also
varies by ``tau2 * sum_i w_i^2`` (``w_i`` the person's weight in the
contrast), which the fitted model does not see; power then is that of a z
test with the model's SE against the estimate's actual spread,

    power = Phi((|d| - c SE_model) / SE_true) + Phi((-|d| - c SE_model) / SE_true).

A blocked design has ``sum(r^2) = 0`` for the period model (the effect is not
identified; power is undefined, not low).

Within-person coupling. The slope of the region on a session-day EMA mean
``x`` with within-person variance ``vx = L^2 + (1 - L^2) E[1/m]`` is
``b = c L / vx``; with ``n_w`` within-person degrees of freedom and
person-specific slopes of SD ``c_sd L / vx``,

    Var(b) = (s2_y - b^2 vx) / (vx n_w) + tau_b^2 / N,      df = N - 1.

R_c (Spearman-Brown). Over k channels R_c = k rho / (1 + (k - 1) rho) with
rho the single-channel ``ps / (ps + e)``: the value the G-theory estimate
should centre on.

These ignore the estimation of variance components, serial correlation of
the latent states and the ramp/delay of an effect; the simulation does not.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from ..longitudinal.planner import spearman_brown
from .generate import ema_attenuation
from .scenario import Design, Scenario


def planned_switches(design: Design) -> np.ndarray:
    """First treatment session per person (NaN for never treated), as the simulator assigns them."""
    n = design.n_subjects
    n_treated = n - int(round(n * 0.5)) if design.n_arms == 2 else n
    if design.schedule == "none" or n_treated == 0:
        return np.full(n, np.nan)
    lo, hi = design.switch_range()
    if design.schedule == "blocked":
        slots = np.full(n_treated, design.n_baseline() + 1.0)
    else:
        slots = np.round(np.linspace(lo, hi, n_treated))
    return np.concatenate([np.full(n - n_treated, np.nan), slots])


def _residualised(design: Design, time_model: str, subject_slopes: bool) -> tuple[np.ndarray, np.ndarray]:
    """Residual of the planned treatment indicator after person and time terms (I x S), and the indicator."""
    S = design.n_sessions
    k = planned_switches(design)
    t = np.arange(1, S + 1, dtype=float)
    X = (t[None, :] >= np.nan_to_num(k, nan=np.inf)[:, None]).astype(float)
    I = X.shape[0]
    tc = (t - t.mean()) / t.std()
    cols = [np.kron(np.eye(I), np.ones((S, 1)))]
    if subject_slopes:
        cols.append(np.kron(np.eye(I), tc[:, None]))
    cols.append(np.tile(np.eye(S)[:, 1:], (I, 1)) if time_model == "period" else np.tile(tc[:, None], (I, 1)))
    Z = np.hstack(cols)
    x = X.ravel()
    r = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
    r[np.abs(r) < 1e-10] = 0.0
    return r.reshape(I, S), X


def phase_power(scenario: Scenario, design: Design, *, time_model: str = "period", alpha: float = 0.05,
                subject_slopes: bool = False) -> dict:
    """Approximate power, SEs and design effect of the multilevel phase effect (scenario units)."""
    if design.schedule == "none":
        return dict(power=np.nan, se_model=np.nan, se_true=np.nan, identified=False)
    r, X = _residualised(design, time_model, subject_slopes)
    ss = float((r**2).sum()) * (1 - design.missing)
    if ss <= 1e-9:
        return dict(power=np.nan, se_model=np.inf, se_true=np.inf, identified=False)
    s2 = 1.0 + scenario.coupling**2 + scenario.coupling_sd**2
    w = (r * X).sum(axis=1) / (r**2).sum()
    d, q = scenario.treatment, scenario.responder_rate
    tau2 = q * scenario.treatment_sd**2 + d**2 * q * (1 - q)
    se_model = np.sqrt(s2 / ss)
    se_true = np.sqrt(se_model**2 + tau2 * float((w**2).sum()))
    df = design.n_subjects * design.n_sessions * (1 - design.missing) - design.n_sessions - 1
    return dict(power=_power(d * q, se_model, se_true, df, alpha), se_model=float(se_model),
                se_true=float(se_true), identified=True)


def coupling_power(scenario: Scenario, design: Design, *, alpha: float = 0.05) -> dict:
    """Approximate power and SE of the within-person coupling slope (scenario units per EMA unit)."""
    L = scenario.ema_loading
    A = ema_attenuation(scenario, design)
    vx = L / A
    b = scenario.coupling * A
    s2y = 1.0 + scenario.coupling**2 + scenario.coupling_sd**2
    p_answer = 1 - (1 - design.compliance) ** scenario.prompts_per_day
    k = design.n_sessions * (1 - design.missing) * p_answer
    n_w = design.n_subjects * max(k - 1, 1.0)
    tau_b = scenario.coupling_sd * A
    se = np.sqrt((s2y - b**2 * vx) / (vx * n_w) + tau_b**2 / design.n_subjects)
    return dict(power=_power(b, se, se, max(design.n_subjects - 1, 1), alpha), se_model=float(se),
                se_true=float(se), identified=True)


def rc_expected(scenario: Scenario, n_elements: int = 31) -> dict:
    """Spearman-Brown R_c over ``n_elements`` channels from the single-channel components."""
    v = scenario.components()
    u = scenario.unit()
    ps = v["var_person_session"] + (scenario.coupling * u) ** 2 + (scenario.coupling_sd * u) ** 2
    rho = ps / (ps + v["var_error"])
    return dict(expected=float(spearman_brown(rho, n_elements)), rho_single=float(rho))


def _power(d: float, se_model: float, se_true: float, df: float, alpha: float) -> float:
    c = stats.t.ppf(1 - alpha / 2, max(df, 1))
    return float(stats.norm.cdf((abs(d) - c * se_model) / se_true) + stats.norm.cdf((-abs(d) - c * se_model) / se_true))


def analytic(analysis: str, scenario: Scenario, design: Design, alpha: float = 0.05) -> dict:
    """The closed-form approximation for ``analysis`` where one exists, else an empty dict.

    Keys: ``power`` (two-sided, level alpha), ``se_model``, ``se_true``,
    ``identified``; for ``gtheory_rc`` ``expected`` (the Spearman-Brown R_c).
    """
    if analysis in ("phase_period", "phase_linear"):
        return phase_power(scenario, design, time_model=analysis.split("_")[1], alpha=alpha)
    if analysis == "coupling":
        return coupling_power(scenario, design, alpha=alpha)
    if analysis == "gtheory_rc":
        return rc_expected(scenario)
    return {}
