"""Modality ablation and permutation importance recover a planted lead and nothing else."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("sklearn")  # the [ml] extra

from karun.ml import (PooledLinear, daily_panel, evaluate, make_dataset, modality_ablation,
                              permutation_importance)

from helpers_ml import ar1_study


def _ds(coupling: float, seed: int):
    """y led by x (modality ema) plus an unrelated wristband measure z."""
    study = ar1_study(n_subjects=10, n_days=60, phi=0.5, coupling=coupling, seed=seed)
    s = study.streams[study.streams.measure == "x"].copy()
    s["modality"], s["measure"] = "wristband", "z"
    s["value"] = np.random.default_rng(seed + 100).standard_normal(len(s))
    study.add_streams(s)
    return make_dataset(daily_panel(study), "ema:y", lags=2)


@pytest.mark.parametrize("coupling, informative", [(0.6, {"ema"}), (0.0, set())])
def test_ablation_calls_only_planted_modalities_informative(coupling, informative):
    abl = modality_ablation(_ds(coupling, seed=4), PooledLinear(), "hybrid")
    called = set(abl.loc[(abl.q < 0.05) & (abl.modality != "history"), "modality"])
    assert called == informative
    drop = abl[abl.variant == "drop"].set_index("modality")
    assert drop.loc["history", "skill"] > 0.1                          # the AR(1) part always matters
    if informative:
        add = abl[abl.variant == "add"].set_index("modality")
        assert add.loc["ema", "skill"] > 0.2 and abs(add.loc["wristband", "skill"]) < 0.05


def test_permutation_importance_matches_the_plant():
    ds = _ds(0.6, seed=5)
    ev = evaluate(ds, PooledLinear(), "hybrid")
    perm = permutation_importance(ev, ds, n_repeats=3).set_index("group")
    assert perm.loc["ema", "importance"] > 0.3 and perm.loc["ema", "q"] < 0.01
    assert perm.loc["wristband", "q"] > 0.05 and abs(perm.loc["wristband", "importance"]) < 0.05
    by_source = permutation_importance(ev, ds, groups="source", n_repeats=2).set_index("group")
    assert by_source["importance"].idxmax() == "ema:x"


def test_permutation_needs_kept_models():
    ds = _ds(0.6, seed=5)
    with pytest.raises(ValueError, match="keep_models"):
        permutation_importance(evaluate(ds, PooledLinear(), "hybrid", keep_models=False), ds)
