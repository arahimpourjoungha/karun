"""Missing-data diagnostics and delta-adjusted multiple imputation, on planted MNAR EMA."""
import numpy as np
import pandas as pd
import pytest

from helpers_intervention import make_study
from karun.missing import (attach_phase, compliance_summary, delta_adjusted_mi, impute_mar,
                                   missingness_diagnostics, prompt_occasions, rubin_pool, session_occasions,
                                   tipping_points)
from karun.simulate import null_config, simulate_study


def ema(mnar, seed, compliance=0.75, n_subjects=10):
    cfg = null_config(n_subjects=n_subjects, n_sessions=10, minute_coverage="none", tasks=("NBack",), seed=seed)
    cfg.brain.fnirs = cfg.brain.eeg = False
    cfg.ema.mnar, cfg.ema.compliance, cfg.ema.item_skip = mnar, compliance, 0.0
    sim = simulate_study(cfg)
    return attach_phase(prompt_occasions(sim.truth.ema_prompts, ["stressed"]), sim.study)


@pytest.fixture(scope="module")
def mnar_pair():
    return ema(-1.5, 11), ema(0.0, 11, compliance=1 - 1e-9)


def test_occasion_tables_have_one_row_per_scheduled_occasion(mnar_pair):
    obs, full = mnar_pair
    assert len(obs) == len(full) and full["value"].notna().all() and obs["value"].isna().mean() > 0.2
    assert {"phase", "treated"} <= set(obs.columns) and obs["treated"].any() and not obs["treated"].all()
    c = compliance_summary(obs, by=("subject", "phase"))
    assert (c["observed"] + c["missing"] == c["scheduled"]).all() and (c["longest_missing_run"] >= 1).all()


def test_diagnostic_detects_planted_mnar(mnar_pair):
    D = missingness_diagnostics(mnar_pair[0])
    pv = D.pooled.set_index("term").loc["previous_value"]
    assert pv["log_odds"] > 0 and pv["p"] < 0.05           # skipped after high observed stress
    assert D.mcar_rejected()["stressed"] and "not MCAR" in D.message
    assert {"subject", "term", "log_odds"} <= set(D.per_person.columns)


def test_diagnostic_previous_value_is_near_zero_under_mcar():
    D = missingness_diagnostics(ema(0.0, 12))
    assert abs(D.pooled.set_index("term").loc["previous_value", "log_odds"]) < 0.15


def test_session_occasions_mark_missing_sessions():
    st = make_study(n_subjects=2, n_sessions=10, switch=5, n_features=1, rng=0)
    st.features = st.features[~((st.features.subject == "s01") & st.features.session.isin(["3", "4"]))]
    occ = session_occasions(st, "f00")
    assert len(occ) == 20 and occ["value"].isna().sum() == 2 and occ["treated"].sum() == 10


def test_rubin_pool_matches_hand_computation():
    q, u = [1.0, 2.0, 3.0], [0.5, 0.5, 0.5]
    r = rubin_pool(q, u)
    T = 0.5 + (1 + 1 / 3) * 1.0
    assert r["estimate"] == 2.0 and r["se"] == pytest.approx(np.sqrt(T))
    lam = (4 / 3) / T
    assert r["df"] == pytest.approx(2 / lam**2) and r["fmi"] == pytest.approx(lam)
    assert rubin_pool(q, u, df_complete=10)["df"] < r["df"]


def test_tipping_points_interpolate_where_the_interval_reaches_the_null():
    T = pd.DataFrame(dict(delta=[0, 1, 2, 3], low=[0.3, 0.1, -0.1, -0.3], high=[1.0, 0.8, 0.6, 0.4]))
    assert tipping_points(T, 0.0) == {"below": None, "above": pytest.approx(1.5)}


def person_mean(df):
    daily = df.groupby(pd.to_datetime(df["time"]).dt.normalize())["value"].mean()
    return daily.mean(), daily.std(ddof=1) / np.sqrt(daily.size), daily.size - 1


def test_delta_curve_brackets_the_complete_data_truth(mnar_pair):
    obs, full = mnar_pair
    sb = sorted(obs["subject"].unique())[0]
    q = obs[obs.subject == sb].reset_index(drop=True)
    f = full.set_index(["subject", "time"]).loc[list(zip(q.subject, q.time)), "value"].to_numpy()
    truth = person_mean(q.assign(value=f))[0]
    miss = q["value"].isna().to_numpy()
    imps, _, _ = impute_mar(q, fixed=["treated"], m=10, rng=5)
    oracle = f[miss].mean() - imps.mean()
    R = delta_adjusted_mi(q, person_mean, deltas=[0, 0.5, 1, 1.5, 2, 2.5, oracle], fixed=["treated"], m=10,
                          null=truth, rng=5)
    T = R.table.set_index("delta")
    assert T.loc[0.0, "estimate"] < truth < T.loc[2.5, "estimate"]     # MAR is biased low; the curve brackets
    assert T.loc[oracle, "low"] <= truth <= T.loc[oracle, "high"]
    assert R.n_missing == miss.sum() and R.sigma > 0 and R.mar["delta"] == 0


def test_mixed_model_imputation_and_shift_column(mnar_pair):
    obs = mnar_pair[0]
    def mean_by_phase(df):
        d = df.groupby(["subject", "treated"])["value"].mean().unstack()
        diff = d[True] - d[False]
        return diff.mean(), diff.std(ddof=1) / np.sqrt(diff.size)
    R = delta_adjusted_mi(obs, mean_by_phase, deltas=[0, 1], fixed=["treated"], shift="treated", m=5, rng=1)
    a, b = R.table["estimate"]
    assert b > a                                    # shifting only treated imputations raises the contrast
    assert R.table["fmi"].between(0, 1).all()
    with pytest.raises(ValueError):
        impute_mar(obs.dropna(subset=["value"]))


def test_jackknife_stays_finite_with_a_strong_time_effect_and_varied_people():
    # regression: warm-starting each leave-one-person-out fit with zero person
    # intercepts next to a large time slope made IRLS diverge (SE ~ 1e15)
    rng = np.random.default_rng(5)
    rows = []
    for i in range(40):
        a = rng.normal(0, 2)
        n = int(rng.integers(30, 90))
        t = np.arange(n, dtype=float)
        miss = rng.random(n) < 1 / (1 + np.exp(-(a + 4.5 * (t / n - 0.5))))
        v = np.where(miss, np.nan, rng.normal(size=n))
        rows.append(pd.DataFrame({"subject": f"p{i}", "time": t, "measure": "m", "value": v,
                                  "cov": rng.normal(size=n)}))
    d = missingness_diagnostics(pd.concat(rows, ignore_index=True), treated=None, covariates=["cov"])
    se = d.pooled.set_index("term")["se"]
    assert np.isfinite(se).all() and (se < 5).all()
    assert 3.0 < d.pooled.set_index("term").loc["time", "log_odds"] < 6.0
