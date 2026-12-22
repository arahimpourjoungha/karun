"""EMA prompts answered from the latent states through an ordinal item model."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import norm

from .config import EMAConfig, EMAItem
from .states import Intraday


def item_cuts(item: EMAItem, between_ratio: float) -> np.ndarray:
    """Thresholds giving equally likely categories over the whole population.

    The latent response has variance ``1 + (between_ratio * loading)^2``
    (unit within-person part plus the trait part), so cutting its normal
    quantiles at ``k / scale`` uses every category about equally often.
    """
    sd = np.sqrt(1.0 + (between_ratio * item.loading) ** 2)
    return item.intercept + sd * norm.ppf(np.arange(1, item.scale) / item.scale)


def check_items(cfg: EMAConfig, states: tuple[str, ...]) -> None:
    for it in cfg.items:
        if it.state not in states:
            raise ValueError(f"EMA item {it.name!r} loads on unknown state {it.state!r}; states are {states}")
        if not 0 < abs(it.loading) < 1:
            raise ValueError(f"EMA item {it.name!r}: |loading| must be in (0, 1), got {it.loading}")
        if it.scale < 2:
            raise ValueError(f"EMA item {it.name!r}: scale must be at least 2")


def simulate_ema(cfg: EMAConfig, enrolled: pd.Timestamp, z: np.ndarray, u: np.ndarray,
                 states: tuple[str, ...], rng: np.random.Generator,
                 intraday: Intraday | None = None) -> pd.DataFrame:
    """All prompts of one subject, answered or not.

    Items answer the state at the response minute: the day's state, plus the
    within-day deviation when ``intraday`` is given.

    Returns one row per prompt: day, prompt (timestamp), answered, response
    (timestamp, to the minute, NaT if unanswered) and one column per item
    holding the 1..scale response, NaN where unanswered or skipped.
    """
    n_days = z.shape[0]
    n = cfg.prompts_per_day
    h0, h1 = cfg.window_hours
    day = np.repeat(np.arange(n_days), n)
    slot = np.tile(np.arange(n), n_days)
    hours = h0 + (slot + rng.random(day.size)) * (h1 - h0) / n
    base = enrolled.normalize() + pd.to_timedelta(day, unit="D")
    prompt = base + pd.to_timedelta(np.round(hours * 60), unit="min")

    mnar_z = z[day, states.index(cfg.mnar_state)] if cfg.mnar_state in states else np.zeros(day.size)
    answered = rng.random(day.size) < expit(logit(cfg.compliance) + cfg.mnar * mnar_z)
    delay = rng.integers(0, cfg.max_delay_minutes + 1, day.size)
    response = pd.Series(prompt + pd.to_timedelta(delay, unit="min")).where(answered)

    out = pd.DataFrame({"day": day, "prompt": prompt, "answered": answered, "response": response})
    zm = z[day]
    if intraday is not None:
        zm = zm + intraday.at(day, np.round(hours * 60) + delay)
    for it in cfg.items:
        k = states.index(it.state)
        lam, lam_b = it.loading, cfg.between_loading_ratio * it.loading
        ystar = (it.intercept + lam * zm[:, k] + lam_b * u[k]
                 + np.sqrt(1 - lam * lam) * rng.standard_normal(day.size))
        y = 1.0 + np.searchsorted(item_cuts(it, cfg.between_loading_ratio), ystar)
        y[~answered | (rng.random(day.size) < cfg.item_skip)] = np.nan
        out[it.name] = y
    return out


def ema_streams(subject: str, prompts: pd.DataFrame, items: tuple[EMAItem, ...]) -> pd.DataFrame:
    """Answered items in long format, stamped at the response minute."""
    names = [it.name for it in items]
    a = prompts[prompts["answered"]]
    long = a.melt(id_vars=["response"], value_vars=names, var_name="measure").dropna(subset=["value"])
    return pd.DataFrame({"subject": subject, "timestamp": long["response"].to_numpy(), "modality": "ema",
                         "measure": long["measure"].to_numpy(), "value": long["value"].to_numpy()})
