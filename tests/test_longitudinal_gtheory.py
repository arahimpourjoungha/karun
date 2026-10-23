import numpy as np
import pytest

from helpers_longitudinal import MAP_KEY, feature_study, map_study
from precisionwear.design import DesignError
from precisionwear.longitudinal import gtheory

N_SUBJ, N_SESS, N_EL = 6, 10, 20


@pytest.fixture(scope="module")
def state_and_trait():
    rng = np.random.default_rng(11)
    # a state measure: the whole profile moves with the occasion, people barely differ
    state = map_study(rng, N_SUBJ, N_SESS, N_EL, var_p=0.02, var_ps=1.0, var_c=0.5, var_pc=0.0, var_e=0.5)
    # a trait measure: people differ in level and shape, occasions do not move them
    trait = map_study(rng, N_SUBJ, N_SESS, N_EL, var_p=1.0, var_ps=0.0, var_c=0.5, var_pc=0.3, var_e=0.5)
    return gtheory(state, MAP_KEY), gtheory(trait, MAP_KEY)


def test_double_dissociation(state_and_trait):
    s, t = state_and_trait
    # single-element coefficients: the honest reading
    assert s.Rc_single > 0.55 and s.R1F_single < 0.2          # planted 0.67 and 0.04
    assert t.Rc_single < 0.1 and t.R1F_single > 0.6           # planted 0.00 and 0.72
    assert s.Rc_single > t.Rc_single and t.R1F_single > s.R1F_single


def test_planted_components_recovered(state_and_trait):
    s, _ = state_and_trait
    v = s.components.set_index("component")["variance"]
    assert v["personSession"] == pytest.approx(1.0, rel=0.35)
    assert v["residual"] == pytest.approx(0.5, rel=0.1)
    assert v["personChannel"] < 0.05


def test_pooling_saturates_both(state_and_trait):
    s, t = state_and_trait
    # averaged over 20 elements both coefficients look excellent, which is why single-element values lead;
    # each is checked on the measure that has the variance it rests on (the state's person variance can be
    # estimated as exactly zero, and zero does not grow with pooling)
    assert s.Rc > 0.95 and s.Rc > s.Rc_single
    assert t.R1F > 0.95 and t.R1F > t.R1F_single


def test_one_person_gives_rc_and_undefined_r1f():
    st = map_study(np.random.default_rng(1), 1, 15, 20, var_ps=1.0, var_c=0.5, var_e=0.5)
    g = gtheory(st, MAP_KEY)
    assert 0.5 < g.Rc_single < 0.85 and np.isnan(g.R1F) and np.isnan(g.R1F_single)
    assert "not estimable" in g.note


def test_feature_items_as_elements():
    rng = np.random.default_rng(2)
    day = rng.normal(0, 1, (5, 12, 1))                       # daily mood moves all items together
    items = day + rng.normal(0, 0.6, (5, 12, 4))
    st = feature_study({f"mood{j}": items[:, :, j] for j in range(4)})
    g = gtheory(st, [f"mood{j}" for j in range(4)])
    assert g.n_elements == 4 and g.Rc > 0.8                   # planted 1 / (1 + 0.36/4) = 0.92
    with pytest.raises(ValueError, match="one element"):
        gtheory(st, ["mood0"])


def test_refused_without_repeated_sessions():
    st = map_study(np.random.default_rng(0), 10, 1, 20)
    with pytest.raises(DesignError, match="group"):
        gtheory(st, MAP_KEY)
