"""Cross-domain effect-size comparison; clinical pre/post kept as a separate metric."""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from helpers_intervention import make_study  # noqa: E402

from precisionwear import Study  # noqa: E402
from precisionwear.intervention import clinical_change, domain_comparison, phase_effects  # noqa: E402


@pytest.fixture(scope="module")
def effects():
    brain = make_study(n_sessions=20, switch=10, n_features=20, effect=1.2, rng=0)
    ema = make_study(n_sessions=20, switch=10, n_features=20, modality="ema", rng=1)
    brain.add_features(ema.features)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return phase_effects(brain, n_boot=200, n_perm=300, rng=0)


def test_domains_compared_on_excess_over_chance(effects):
    D = domain_comparison(effects)
    S = D.summary.set_index(["subject", "domain"])
    assert set(D.effects.domain) == {"brain", "EMA"}
    assert S.loc[("s01", "brain"), "median_excess_abs_g"] > 0.5
    assert abs(S.loc[("s01", "EMA"), "median_excess_abs_g"]) < 0.3
    assert S.loc[("s01", "EMA"), "n_p"] <= 4 and S.loc[("s01", "EMA"), "expected_n_p"] == pytest.approx(1.0)
    assert S.loc[("all", "brain"), "n_measures"] == 20
    custom = domain_comparison(effects, domains=lambda r: "early" if r.measure < "f10" else "late")
    assert set(custom.summary.domain) == {"early", "late"}


def test_clinical_change_is_its_own_metric(effects):
    scores = pd.DataFrame(dict(subject="s01", scale=["inattention"] * 2 + ["hyperactivity"] * 2,
                               time=["pre", "post"] * 2, score=[70, 58, 65, 66]))
    C = clinical_change(scores, scale_sd={"inattention": 10, "hyperactivity": 10})
    assert C.set_index("scale").change_sd_units.to_dict() == {"hyperactivity": 0.1, "inattention": -1.2}
    D = domain_comparison(effects, clinical=C)
    assert "clinical" not in set(D.summary.domain) and D.clinical is C
    with pytest.raises(ValueError, match="normative SD"):
        clinical_change(scores, scale_sd={"inattention": 10})


def test_clinical_change_from_study():
    st = Study(sessions=pd.DataFrame(dict(subject="a", session=["pre", "post"], phase=["pre", "post"],
                                          order=[1.0, 2.0], task="all")),
               features=pd.DataFrame(dict(subject="a", session=["pre", "post"], modality="clinical",
                                          measure="total", value=[50.0, 35.0])))
    C = clinical_change(st, scale_sd=15)
    assert C.change.iloc[0] == -15 and C.change_sd_units.iloc[0] == -1
    assert np.isfinite(C.pre).all()
