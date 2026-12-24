"""Treatment-response prediction: finds a planted moderator, is not fooled by regression to the mean."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")  # the [ml] extra

from karun.ml import daily_panel, evaluate_response, response_table

from helpers_ml import MOOD, simulated


def _table(n: int, moderator: float, seed: int) -> pd.DataFrame:
    """Observed pre = true level + error; post = true level + moderator * x + error."""
    rng = np.random.default_rng(seed)
    level = rng.standard_normal(n)
    x, noise = rng.standard_normal(n), rng.standard_normal(n)
    pre = level + 0.7 * rng.standard_normal(n)
    post = level + 0.5 + moderator * x + 0.7 * rng.standard_normal(n)
    return pd.DataFrame({"subject": [f"S{i}" for i in range(n)], "post": post, "pre": pre,
                         "pre_sd": 1 + 0.1 * rng.standard_normal(n), "base:x": x, "base:noise": noise})


def test_planted_moderator_is_found():
    r = evaluate_response(_table(24, moderator=1.0, seed=0), n_permutations=99)
    assert r.skill > 0.3 and r.p < 0.05


def test_regression_to_the_mean_is_not_mistaken_for_prediction():
    t = _table(24, moderator=0.0, seed=1)
    change = t.post - t.pre
    assert np.corrcoef(t.pre, change)[0, 1] < -0.3          # the artefact a change-score analysis would report
    r = evaluate_response(t, n_permutations=99)
    assert r.skill < 0.1 and r.p > 0.05


def test_response_table_from_a_simulated_study():
    sim = simulated("demo")
    panel = daily_panel(sim.study).composite("ema:mood", MOOD)
    t = response_table(panel, "ema:mood", predictors=["ema:energetic", "wristband:SleepMinutes"])
    treated = sim.truth.subjects.dropna(subset=["switch_session"])["subject"].astype(str)
    assert set(t.subject) <= set(treated) and len(t) >= 0.8 * len(treated)
    assert list(t.columns[:4]) == ["subject", "post", "pre", "pre_sd"]
    assert {"base:ema:energetic", "base:wristband:SleepMinutes"} <= set(t.columns)
    # mood is planted to rise by 0.4 within-person SD on treatment
    assert (t.post - t.pre).mean() > 0
    r = evaluate_response(t, n_permutations=19)
    assert 0 < r.p <= 1 and len(r.predictions) == len(t)


def test_response_refuses_without_a_treatment_phase():
    panel = daily_panel(simulated("demo").study)
    with pytest.raises(ValueError, match="treatment schedule"):
        response_table(type(panel)(data=panel.data.drop(columns="design:treated"), columns=panel.columns),
                       "ema:happy")
