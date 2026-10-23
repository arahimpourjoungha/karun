"""The multimodal sequence model: learns a planted lead, survives a missing modality, personalises cheaply."""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from precisionwear.ml import SequenceModel, daily_panel, evaluate, make_dataset  # noqa: E402

from helpers_ml import ar1_study  # noqa: E402

FAST = dict(epochs=150, patience=20)


@pytest.fixture(scope="module")
def ds():
    return make_dataset(daily_panel(ar1_study(n_subjects=8, n_days=60, phi=0.6, coupling=0.8, seed=2)), "ema:y")


def _mse(pred, y):
    return float(np.mean((pred - y) ** 2))


def test_learns_the_planted_lead_under_loso(ds):
    s = evaluate(ds, SequenceModel(**FAST), "loso").summary().set_index("against")
    assert s.loc["ar1", "skill"] > 0.25 and s.loc["ar1", "ci_low"] > 0


def test_tolerates_a_modality_missing_at_test_time(ds):
    train = ds.subjects != "S0"
    m = SequenceModel(**FAST)
    feats = m.features(ds)
    m.fit(ds.X.loc[train, feats], ds.y[train], ds.subjects[train])
    X, y, s = ds.X.loc[~train, feats], ds.y[~train], ds.subjects[~train]
    full, no_ema = m.predict(X, s), m.predict(X, s, drop=("ema",))
    person_mean = ds.baselines.loc[~train, "person_mean"].to_numpy()
    assert np.isfinite(no_ema).all()
    assert _mse(full, y) < _mse(no_ema, y)                       # the lead was in the dropped modality
    assert _mse(no_ema, y) < _mse(person_mean, y)                # history alone still carries the AR(1)


def test_personalize_moves_only_the_persons_embedding(ds):
    train = ds.subjects != "S1"
    m = SequenceModel(**FAST)
    feats = m.features(ds)
    m.fit(ds.X.loc[train, feats], ds.y[train], ds.subjects[train])
    before = {k: v.clone() for k, v in m.net_.state_dict().items()}
    own = ~train
    m.personalize(ds.X.loc[own, feats], ds.y[own] + 1.0, ds.subjects[own])   # a person 1 unit above
    after = m.net_.state_dict()
    for k, v in before.items():
        if k != "person.weight":
            assert torch.equal(v, after[k]), k
    new = after["person.weight"][m.people_["S1"]]
    assert not torch.allclose(new, after["person.weight"][0])
    shift = m.predict(ds.X.loc[own, feats], ds.subjects[own]) - SequenceModel.predict(
        m, ds.X.loc[own, feats], np.array(["unseen"] * own.sum()))
    assert shift.mean() > 0.2


def test_fit_is_reproducible(ds):
    feats = SequenceModel().features(ds)
    p = [SequenceModel(seed=3, **FAST).fit(ds.X[feats], ds.y, ds.subjects).predict(ds.X[feats], ds.subjects)
         for _ in range(2)]
    np.testing.assert_allclose(p[0], p[1])
