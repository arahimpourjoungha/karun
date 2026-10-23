import numpy as np
import pytest
from wnirs.analysis import rmcorr

from helpers_longitudinal import feature_study
from precisionwear.coupling import coupling, person_correlations, rm_correlation
from precisionwear.design import DesignError


def simpson(rng, n_subj=12, n_sess=15, within=0.5, between=-1.0, slope_sd=0.0):
    """Person means of x spread widely; y falls with the person mean but rises with x within a person."""
    mx = rng.normal(0, 2, (n_subj, 1))
    dx = rng.normal(0, 1, (n_subj, n_sess))
    bw = within + rng.normal(0, slope_sd, (n_subj, 1))
    y = between * mx + bw * dx + rng.normal(0, 0.5, (n_subj, 1)) + rng.normal(0, 0.5, (n_subj, n_sess))
    return feature_study({"ema:stress": mx + dx, "wristband:hr": y})


def test_within_and_between_of_opposite_sign_are_both_recovered():
    st = simpson(np.random.default_rng(0))
    W = st.wide()
    pooled = np.polyfit(W["ema:stress"], W["wristband:hr"], 1)[0]
    assert pooled < 0                                    # pooling gets the within-person sign wrong
    row = coupling(st, "hr", "stress").table.iloc[0]
    assert row["beta_within"] == pytest.approx(0.5, abs=0.08) and row["p_within"] < 1e-6
    assert row["beta_between"] == pytest.approx(-1.0, abs=0.3) and row["p_between"] < 0.01
    assert row["random_slope"] and row["model"] == "mixed"


def test_between_effect_withheld_below_eight_people():
    res = coupling(simpson(np.random.default_rng(1), n_subj=5), "hr", "stress")
    row = res.table.iloc[0]
    assert np.isfinite(row["beta_within"]) and np.isnan(row["beta_between"])
    assert any("withheld" in n for n in res.notes)


def test_random_slope_sd_recovered():
    st = simpson(np.random.default_rng(2), n_subj=20, n_sess=20, slope_sd=0.3)
    row = coupling(st, "hr", "stress").table.iloc[0]
    assert row["slope_sd"] == pytest.approx(0.3, abs=0.12)


def test_null_false_positive_rate_of_within_effect():
    rng = np.random.default_rng(3)
    hits = []
    for _ in range(120):
        st = simpson(rng, n_subj=8, n_sess=10, within=0.0, slope_sd=0.0)
        hits.append(coupling(st, "hr", "stress").table["p_within"].iloc[0] < 0.05)
    # the random-slope term is tested on G - 1 df (containment), which is exact when slopes differ between
    # people and conservative when, as here, they do not (about 1.5% at 8 people over 2000 replicates)
    assert np.mean(hits) <= 0.10


def test_reports_the_requested_coefficient_not_the_last_one():
    rng = np.random.default_rng(4)
    mx = rng.normal(0, 1, (10, 1))
    x = mx + rng.normal(0, 1, (10, 12))
    sleep = rng.normal(0, 1, (10, 12))
    y = 0.3 * (x - mx) + 2.0 * sleep + rng.normal(0, 0.3, (10, 12))
    st = feature_study({"ema:stress": x, "ema:sleep": sleep, "fnirs:dlpfc": y})
    row = coupling(st, "dlpfc", "stress", covariates=["sleep", "order"]).table.iloc[0]
    assert row["beta_within"] == pytest.approx(0.3, abs=0.06)


def test_one_person_is_ordinary_regression():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(1, 30))
    st = feature_study({"stress": x, "hr": 0.7 * x + rng.normal(0, 0.5, (1, 30))})
    res = coupling(st, "hr", "stress")
    row = res.table.iloc[0]
    assert row["model"] == "ols" and not row["random_slope"]
    assert row["beta_within"] == pytest.approx(res.per_subject["slope"].iloc[0])
    assert np.isnan(row["beta_between"])


def test_several_pairs_get_fdr():
    st = simpson(np.random.default_rng(6))
    rng = np.random.default_rng(7)
    st.add_features(st.features[st.features.measure == "hr"].assign(measure="noise",
                                                                    value=lambda d: rng.normal(size=len(d))))
    T = coupling(st, ["hr", "noise"], "stress").table
    assert list(T["y"]) == ["wristband:hr", "wristband:noise"]
    assert T["q_within"].iloc[0] < 0.001 and T["q_within"].iloc[1] >= T["p_within"].iloc[1]


def test_needs_enough_paired_sessions():
    rng = np.random.default_rng(8)
    st = feature_study({"stress": rng.normal(size=(2, 4)), "hr": rng.normal(size=(2, 4))})
    with pytest.raises(DesignError, match="at least 5 sessions"):
        coupling(st, "hr", "stress")


def test_person_correlations_find_the_coupled_people_only():
    rng = np.random.default_rng(9)
    gain = np.array([1.0, 1.0, 1.0, 0, 0, 0])[:, None]
    hit_coupled, hit_null = [], []
    for _ in range(30):
        x = rng.normal(size=(6, 25))
        st = feature_study({"stress": x, "hr": gain * x + rng.normal(0, 0.5, (6, 25))})
        q = person_correlations(st, "stress", "hr")["q"].to_numpy()
        hit_coupled += list(q[:3] < 0.05)
        hit_null += list(q[3:] < 0.05)
    assert np.mean(hit_coupled) == 1.0
    assert np.mean(hit_null) <= 0.1                         # BH lets a few through when half are real


def test_person_correlations_bh_controls_familywise_error_under_global_null():
    rng = np.random.default_rng(10)
    any_q, any_p = [], []
    for _ in range(200):
        st = feature_study({"stress": rng.normal(size=(6, 12)), "hr": rng.normal(size=(6, 12))})
        pc = person_correlations(st, "stress", "hr")
        any_q.append((pc["q"] < 0.05).any())
        any_p.append((pc["p"] < 0.05).any())
    assert np.mean(any_q) <= 0.09                           # nominal 0.05
    assert np.mean(any_p) > 0.18                            # uncorrected: about 1 - 0.95**6 = 0.26


def test_rm_correlation_matches_wnirs_and_ignores_person_means():
    st = simpson(np.random.default_rng(11))
    rc = rm_correlation(st, "stress", "hr")
    W = st.wide()
    ref = rmcorr(W["ema:stress"], W["wristband:hr"], W["subject"])
    assert rc.r == pytest.approx(ref.r) and rc.r > 0.5 and rc.df == len(W) - 12 - 1
