"""Evaluation protocols respect time and people, and skill is computed against the right baselines."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")  # the [ml] extra

from karun.ml import (IdiographicLinear, PooledBoosting, PooledLinear, benchmark, compare, daily_panel,
                              evaluate, make_dataset, summarise_skill)

from helpers_ml import ar1_study


@pytest.fixture(scope="module")
def ar1():
    return make_dataset(daily_panel(ar1_study(n_subjects=8, n_days=60, phi=0.6, coupling=0.8)), "ema:y", lags=2)


@dataclass
class Spy:
    """Records what it was trained on; predicts the training mean."""
    idiographic: bool = False
    log: list = field(default_factory=list)

    def features(self, ds):
        self.ds = ds
        return ["history:ema:y[lag1]"]

    def clone(self):
        return self

    def fit(self, X, y, subjects):
        self.mean, self.trained = float(np.mean(y)), (set(subjects), X.index)
        return self

    def personalize(self, X, y, subjects):
        self.personal = (set(subjects), X.index)
        return self

    def predict(self, X, subjects):
        self.log.append({"trained": self.trained, "personal": getattr(self, "personal", None),
                         "test_subjects": set(subjects), "test": X.index})
        return np.full(len(X), self.mean)


@pytest.mark.parametrize("protocol", ["within", "loso", "hybrid"])
def test_training_never_sees_the_test_period_or_person(ar1, protocol):
    spy = Spy()
    evaluate(ar1, spy, protocol, min_train=15, step=5)
    days = ar1.rows["day"].to_numpy()
    for entry in spy.log:
        subj, idx = entry["trained"]
        (test_subject,) = entry["test_subjects"]
        if protocol == "within":
            assert subj == {test_subject}
            assert days[idx].max() < days[entry["test"]].min()
        else:
            assert test_subject not in subj                                 # population part never sees them
        if protocol == "hybrid" and entry["personal"] is not None:
            psubj, pidx = entry["personal"]
            assert psubj == {test_subject} and days[pidx].max() < days[entry["test"]].min()


def test_protocols_score_identical_rows(ar1):
    rows = [evaluate(ar1, PooledLinear(), p, min_train=15).predictions[["subject", "date"]] for p in
            ("loso", "hybrid")]
    rows.append(evaluate(ar1, IdiographicLinear(), "within", min_train=15).predictions[["subject", "date"]])
    for r in rows[1:]:
        pd.testing.assert_frame_equal(rows[0], r)
    assert rows[0].groupby("subject").size().min() == ar1.rows.groupby("subject").size().min() - 15


def test_idiographic_models_refuse_population_protocols(ar1):
    for p in ("loso", "hybrid"):
        with pytest.raises(ValueError, match="idiographic"):
            evaluate(ar1, IdiographicLinear(), p)


def test_planted_lead_is_learned_and_beats_every_baseline(ar1):
    """y depends on yesterday's x (coupling 0.8 vs noise 0.5): any model using x must beat AR(1) by far."""
    for model, p in ((IdiographicLinear(), "within"), (PooledLinear(), "hybrid"), (PooledBoosting(), "loso")):
        s = evaluate(ar1, model, p).summary().set_index("against")
        assert s.loc["ar1", "skill"] > 0.3 and s.loc["ar1", "ci_low"] > 0
        assert (s["p_t"] < 0.01).all()


def test_without_the_lead_nothing_beats_ar1():
    """A pure AR(1): the person AR(1) baseline is the right model, so learned skill against it is ~0."""
    ds = make_dataset(daily_panel(ar1_study(n_subjects=10, n_days=60, phi=0.6, coupling=0.0, seed=3)), "ema:y")
    s = evaluate(ds, PooledLinear(), "hybrid").summary().set_index("against")
    assert abs(s.loc["ar1", "skill"]) < 0.06 and s.loc["ar1", "ci_low"] < 0.01
    assert s.loc["person_mean", "skill"] > 0.15                          # the dynamics are there to be found
    assert s.loc["persistence", "skill"] > 0.1


def test_skill_arithmetic():
    pred = pd.DataFrame({"subject": ["a"] * 4 + ["b"] * 4, "y": [0, 1, 0, 1, 0, 1, 0, 1.0],
                         "m": [0, 1, 0, 1, 0.5, 0.5, 0.5, 0.5], "ref": [0.5] * 8})
    s = summarise_skill(pred, "m", ["ref"]).iloc[0]
    assert s["skill"] == pytest.approx(0.5)            # subject a: 1 - 0/0.25, b: 1 - 0.25/0.25
    assert s["pooled_skill"] == pytest.approx(0.5)
    assert s["n_subjects"] == 2 and s["n_rows"] == 8


def test_compare_and_benchmark(ar1):
    table, evals = benchmark(ar1, {"idio": IdiographicLinear(), "pooled": PooledLinear()}, ("within", "hybrid"))
    assert set(zip(table.model, table.protocol)) == {("idio", "within"), ("pooled", "within"), ("pooled", "hybrid")}
    c = compare(evals[("pooled", "hybrid")], evals[("idio", "within")])
    assert c.loc[0, "n_subjects"] == 8 and np.isfinite(c.loc[0, "skill"])
