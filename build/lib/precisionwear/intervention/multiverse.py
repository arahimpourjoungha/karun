"""Multiverse analysis: one effect, every defensible pipeline.

When an effect depends on analysis choices (motion correction, physiological
regression, HRF model, exclusion thresholds, which sessions count), reporting
one pipeline makes the result a statement about the analyst. A multiverse
runs the analysis under every combination of choices fixed in advance and
reports all of them: how often the effect is significant, whether its sign is
stable, and which choice moves it (Steegen et al. 2016; Simonsohn, Simmons &
Nelson 2020).

A pipeline here is a sequence of named *steps*, each with a menu of options;
an option is any callable taking the previous step's output. The final
``estimate`` callable turns the processed data into an effect. Universes that
share a prefix of choices share its computation, so an expensive first step
(preprocessing) runs once per option rather than once per universe.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any, Callable, Literal, Mapping, Sequence

import numpy as np
import pandas as pd

Estimate = Callable[[Any], "float | Mapping[str, Any] | pd.DataFrame"]


@dataclass
class MultiverseResult:
    """Every universe's effect, and robustness summaries over them.

    ``universes`` has one column per step holding the option used, the columns
    the estimate returned (at least ``estimate``; ``p`` enables the
    significance summaries), and ``error`` (empty unless the universe failed
    and errors were recorded).
    """
    universes: pd.DataFrame
    steps: list[str]
    alpha: float = 0.05
    key_columns: list[str] | None = None

    @property
    def keys(self) -> list[str]:
        """Result columns that index several effects per universe (e.g. subject, feature).

        ``key_columns`` when given to :func:`multiverse`, else the non-numeric
        result columns.
        """
        if self.key_columns is not None:
            return list(self.key_columns)
        skip = set(self.steps) | {"error"}
        return [c for c in self.universes.columns
                if c not in skip and not pd.api.types.is_numeric_dtype(self.universes[c])
                and not pd.api.types.is_bool_dtype(self.universes[c])]

    def summary(self) -> pd.DataFrame:
        """Robustness per effect (one row per combination of :attr:`keys`).

        n_universes, n_failed, median/min/max estimate, fraction_positive,
        sign_consistency (share of universes agreeing with the majority sign)
        and, when ``p`` was returned, fraction_significant and
        fraction_significant_majority_sign. Universes share data, so these are
        descriptions of robustness, not independent replications; the
        fraction significant is not itself a test.
        """
        U = self.universes
        groups = U.groupby(self.keys, sort=True, dropna=False) if self.keys else [((), U)]
        rows = []
        for key, q in groups:
            e = q["estimate"].to_numpy(float)
            ok = np.isfinite(e)
            pos = float(np.mean(e[ok] > 0)) if ok.any() else np.nan
            row = dict(zip(self.keys, key if isinstance(key, tuple) else (key,))) | dict(
                n_universes=len(q), n_failed=int((~ok).sum()), median_estimate=np.median(e[ok]) if ok.any() else np.nan,
                min_estimate=e[ok].min() if ok.any() else np.nan, max_estimate=e[ok].max() if ok.any() else np.nan,
                fraction_positive=pos, sign_consistency=max(pos, 1 - pos) if ok.any() else np.nan)
            if "p" in q:
                sig = q["p"].to_numpy(float)[ok] < self.alpha
                majority = e[ok] > 0 if pos >= 0.5 else e[ok] < 0
                row |= dict(fraction_significant=float(sig.mean()) if ok.any() else np.nan,
                            fraction_significant_majority_sign=float((sig & majority).mean()) if ok.any() else np.nan)
            rows.append(row)
        return pd.DataFrame(rows)

    def choice_effects(self) -> pd.DataFrame:
        """Median estimate and fraction significant per step x option: which choice moves the result."""
        U = self.universes
        rows = []
        for step in self.steps:
            for (opt, *key), q in U.groupby([step, *self.keys], sort=True, dropna=False):
                e = q["estimate"].to_numpy(float)
                row = dict(zip(self.keys, key)) | dict(step=step, option=opt, n_universes=len(q),
                                                       median_estimate=np.nanmedian(e) if np.isfinite(e).any()
                                                       else np.nan)
                if "p" in q:
                    row["fraction_significant"] = float(np.mean(q["p"].to_numpy(float) < self.alpha))
                rows.append(row)
        return pd.DataFrame(rows)

    def specification_curve(self) -> pd.DataFrame:
        """Universes ranked by estimate within each effect, for a specification-curve plot.

        Adds ``rank`` (0 = smallest estimate) and, when ``p`` is present,
        ``significant``; the step columns give the indicator panel beneath
        the curve.
        """
        U = self.universes.dropna(subset=["estimate"]).sort_values([*self.keys, "estimate"], ignore_index=True)
        U["rank"] = U.groupby(self.keys).cumcount() if self.keys else np.arange(len(U))
        if "p" in U:
            U["significant"] = U["p"] < self.alpha
        return U


def _as_rows(result) -> list[dict]:
    if isinstance(result, pd.DataFrame):
        if "estimate" not in result:
            raise ValueError("A DataFrame returned by estimate needs an 'estimate' column.")
        return result.to_dict("records")
    if isinstance(result, Mapping):
        if "estimate" not in result:
            raise ValueError("A mapping returned by estimate needs an 'estimate' key.")
        return [dict(result)]
    return [dict(estimate=float(result))]


def multiverse(data: Any, steps: Mapping[str, Mapping[str, Callable[[Any], Any]]], estimate: Estimate, *,
               valid: Callable[[dict[str, str]], bool] | None = None, alpha: float = 0.05,
               on_error: Literal["raise", "record"] = "raise", keys: Sequence[str] | None = None) -> MultiverseResult:
    """Run ``estimate`` on ``data`` processed by every combination of step options.

    Parameters
    ----------
    data : any
        Input to the first step (a Study, a recording, a table).
    steps : mapping of step name -> mapping of option name -> callable
        Applied in the given order; each callable takes the previous output.
        An option that should leave the data unchanged is ``lambda x: x``.
    estimate : callable
        Processed data -> a float (the effect), a mapping with at least
        ``"estimate"`` (and optionally ``"p"``, ``"se"``, ...), or a DataFrame
        with an ``estimate`` column and key columns (e.g. one row per subject).
    valid : callable, optional
        Takes ``{step: option}`` and returns False for combinations that are
        not defensible together; those are not run.
    on_error : {"raise", "record"}
        "record" keeps going and stores the exception text in ``error``, so
        a pipeline that fails on some data counts as a failed universe rather
        than silently vanishing.
    keys : sequence of str, optional
        Columns of a DataFrame estimate that identify an effect (default: its
        non-numeric columns).

    What it can conclude: how much the effect depends on the listed choices.
    What it cannot: anything about choices not on the menu, and it is only as
    honest as the menu -- options must be fixed before results are seen, and
    every universe reported.
    """
    names = list(steps)
    if not names:
        raise ValueError("A multiverse needs at least one step with options.")
    for n in names:
        if not steps[n]:
            raise ValueError(f"Step {n!r} has no options.")
    combos = [dict(zip(names, c)) for c in product(*(list(steps[n]) for n in names))]
    wanted = {tuple(c.values()) for c in combos if valid is None or valid(c)}
    if not wanted:
        raise ValueError("Every combination was excluded by `valid`.")
    rows: list[dict] = []

    def run(level: int, x: Any, chosen: tuple[str, ...]) -> None:
        if not any(w[:level] == chosen for w in wanted):
            return
        if level == len(names):
            spec = dict(zip(names, chosen))
            try:
                rows.extend(spec | r | dict(error="") for r in _as_rows(estimate(x)))
            except Exception as err:
                if on_error == "raise":
                    raise
                rows.append(spec | dict(estimate=np.nan, error=f"{type(err).__name__}: {err}"))
            return
        for opt, fn in steps[names[level]].items():
            if not any(w[:level + 1] == chosen + (opt,) for w in wanted):
                continue
            try:
                y = fn(x)
            except Exception as err:
                if on_error == "raise":
                    raise
                for w in wanted:
                    if w[:level + 1] == chosen + (opt,):
                        rows.append(dict(zip(names, w)) | dict(estimate=np.nan, error=f"{type(err).__name__}: {err}"))
                continue
            run(level + 1, y, chosen + (opt,))

    run(0, data, ())
    return MultiverseResult(pd.DataFrame(rows), names, alpha, None if keys is None else list(keys))


def options(values: Sequence[Any], fn: Callable[[Any, Any], Any], *, name: Callable[[Any], str] = str
            ) -> dict[str, Callable[[Any], Any]]:
    """Menu of options from one parameterised function: ``{name(v): lambda x: fn(x, v)}``.

    For a step that is one function with a varying parameter (a threshold, a
    filter cut-off), e.g. ``options([0.5, 0.75, 0.9], lambda s, th: drop_bad(s, th))``.
    """
    return {name(v): (lambda x, v=v: fn(x, v)) for v in values}
