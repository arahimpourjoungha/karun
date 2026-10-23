"""Multiverse: every combination of pipeline choices, with robustness summaries."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from precisionwear.intervention import multiverse, options


def _data(effect, drift, rng=0):
    rng = np.random.default_rng(rng)
    k = np.arange(30.0)
    treated = k >= 15
    return k, treated, effect * treated + drift * k + rng.normal(size=k.size)


def _welch(d):
    _, treated, y = d
    r = stats.ttest_ind(y[treated], y[~treated], equal_var=False)
    return dict(estimate=y[treated].mean() - y[~treated].mean(), p=r.pvalue)


def _detrend(d):
    k, treated, y = d
    return k, treated, y - np.polyval(np.polyfit(k, y, 1), k)


def _winsorise(d):
    return d[0], d[1], np.clip(d[2], *np.percentile(d[2], [5, 95]))


STEPS = dict(trend={"none": lambda d: d, "linear": _detrend}, outliers={"keep": lambda d: d, "winsorise": _winsorise})


def test_robustness_summary_separates_choice_driven_effects():
    # pure drift: "significant" unless a linear trend is removed
    M = multiverse(_data(0.0, 0.2), STEPS, _welch)
    assert len(M.universes) == 4 and set(M.universes.columns) >= {"trend", "outliers", "estimate", "p", "error"}
    S = M.summary().iloc[0]
    assert S.n_universes == 4 and S.fraction_significant == 0.5
    C = M.choice_effects().set_index(["step", "option"])
    assert C.loc[("trend", "none"), "fraction_significant"] == 1
    assert C.loc[("trend", "linear"), "fraction_significant"] == 0
    curve = M.specification_curve()
    assert list(curve["rank"]) == [0, 1, 2, 3] and curve.estimate.is_monotonic_increasing

    real = multiverse(_data(3.0, 0.0), STEPS, _welch).summary().iloc[0]
    assert real.fraction_significant == 1 and real.sign_consistency == 1


def test_shared_prefixes_run_once_and_invalid_combinations_are_skipped():
    calls = []
    steps = dict(a=options([1, 2, 3], lambda x, v: calls.append(v) or x + v),
                 b={"double": lambda x: 2 * x, "same": lambda x: x})
    M = multiverse(0.0, steps, float, valid=lambda c: not (c["a"] == "3" and c["b"] == "double"))
    assert sorted(calls) == [1, 2, 3]
    assert len(M.universes) == 5 and M.universes.estimate.sum() == pytest.approx(2 + 4 + 1 + 2 + 3)


def test_errors_recorded_or_raised_and_table_estimates_keyed():
    def boom(x):
        raise RuntimeError("diverged")
    steps = dict(fit={"ok": lambda x: x, "bad": boom})
    with pytest.raises(RuntimeError):
        multiverse(1.0, steps, float)
    M = multiverse(1.0, steps, float, on_error="record")
    assert M.summary().iloc[0].n_failed == 1 and "diverged" in M.universes.set_index("fit").loc["bad", "error"]

    table = lambda x: pd.DataFrame(dict(subject=["a", "b"], estimate=[x, -x], p=[0.01, 0.5]))  # noqa: E731
    T = multiverse(1.0, dict(scale=options([1, 2], lambda x, v: x * v)), table)
    S = T.summary().set_index("subject")
    assert T.keys == ["subject"] and S.loc["a", "fraction_significant"] == 1 and S.loc["b", "fraction_positive"] == 0
