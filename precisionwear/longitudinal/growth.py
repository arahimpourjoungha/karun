"""Growth curves: is there an average trajectory, and do people differ in their rate of change?

The multilevel growth model y(i,t) = (b0 + u0i) + (b1 + u1i) t + e asks two
population questions. b1 is the average rate of change; var(u1i) is the
statistical form of "people are not all on the same path". Both are
between-person quantities and need between-person replication:

* below 3 people no population trajectory is fitted (a design refusal); use
  :func:`change_detection`, which answers the within-person question a
  precision design supports;
* below 8 people the slope variance is refused, because it would be the
  variance of a handful of slopes. With the default ``random_slope=None`` the
  model then falls back to a random intercept and says so.

A random-intercept model assumes everyone shares one slope, and when they do
not its standard error for the average slope is too small (95% intervals
cover about 78% of the time with 3-6 people whose slopes differ by half
their mean). In the fallback the slope's standard error is therefore the
larger of the model's and the spread of the people's own OLS slopes,
``sd(b_i) / sqrt(G)``, on ``G - 1`` df: the summary-statistics test, which
stays valid whether or not slopes differ, and is wide with 3 people because
3 people say little about an average rate of change.

Every coefficient is read by name, so adding arms or a quadratic term never
shifts which number is reported as "the slope".

Serial correlation. Time is the slowest-varying predictor there is, so when
a person's session residuals carry over from one session to the next,
independent-residual standard errors of the slope are too small.
``residual="car1"`` models the carry-over as decaying with elapsed time
(``"ar1"``: with session position), see :mod:`~precisionwear.longitudinal.mixed_ar`;
``rho`` and the likelihood-ratio p against independent residuals are
reported per element.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from scipy import stats
from wnirs.analysis import fdr_bh

from ..core import Study
from ..design import check, require
from ..design.shape import DataShape
from ._gated import gated_table
from .data import Source, TimeAxis, time_axis
from .mixed import fit_named
from .mixed_ar import Residual

TABLE_COLUMNS = ["element", "intercept", "slope", "slope_se", "slope_df", "slope_p", "slope_q", "intercept_var",
                 "slope_var", "icc", "random_slope", "n_subjects", "n_obs", "residual", "rho", "p_lrt_residual"]


@dataclass
class GrowthCurve:
    """Population growth curves per element plus descriptive per-subject slopes.

    ``arms`` (with ``by_arm=True``) holds, per element and non-reference arm,
    the difference in average slope from the reference arm (the first arm
    in sorted order); ``table['slope']`` is then the reference arm's slope.
    """
    table: pd.DataFrame
    per_subject: pd.DataFrame
    arms: pd.DataFrame = field(default_factory=pd.DataFrame)
    note: str = ""


def growth_curve(study: Study, source: Source, *, task: str | None = None,
                 shape: Literal["linear", "quadratic"] = "linear", random_slope: bool | None = None,
                 by_arm: bool = False, time: TimeAxis = "order", residual: Residual = "iid",
                 override: bool = False) -> GrowthCurve:
    """Multilevel linear (or quadratic) growth curve per element.

    Time runs from each subject's first session (in sessions, or days with
    ``time='start'``) and is centred at the mean occasion for fitting, so the
    intercept is the level at the average occasion and the quadratic term is
    not collinear with the slope.

    Parameters
    ----------
    random_slope : bool, optional
        Fit the between-person slope variance. ``None`` fits it when the
        design allows (8+ people) and otherwise a random intercept only;
        ``True`` with fewer people is refused (``override=True`` fits it with
        a warning, and the estimate is then not a measurement).
    by_arm : bool
        Add arm and time x arm terms (case-control designs only).
    residual : {'iid', 'ar1', 'car1'}
        Residual correlation between a person's sessions, on the ``time``
        axis (module docstring).
    """
    T, _ = gated_table(study, source, "growth_curve", task=task, override=override)
    shape_now = DataShape.from_table(T)
    if random_slope is None:
        random_slope = bool(check(study, "growth_random_slope", shape=shape_now))
        slope_note = "" if random_slope else " (too few people for a slope variance: random intercept only)"
    else:
        if random_slope:
            require(study, "growth_random_slope", shape=shape_now, override=override)
        slope_note = ""
    if by_arm:
        require(study, "growth_by_arm", shape=shape_now, override=override)
    if by_arm:
        T = T[T["arm"] != ""]
    T = T.assign(t=time_axis(T, time))
    rows, arm_rows = [], []
    for el, g in T.groupby("element", sort=False):
        g = g.assign(time=g["t"] - g["t"].mean())
        fixed = ["time"] + (["time2"] if shape == "quadratic" else [])
        if shape == "quadratic":
            g = g.assign(time2=g["time"] ** 2)
        arms = sorted(a for a in g["arm"].unique() if a) if by_arm else []
        for a in arms[1:]:
            g = g.assign(**{f"arm[{a}]": (g["arm"] == a).astype(float),
                            f"time:arm[{a}]": g["time"] * (g["arm"] == a)})
            fixed += [f"arm[{a}]", f"time:arm[{a}]"]
        if g["subject"].nunique() < 2 or len(g) <= len(fixed) + 2:
            continue
        fit = fit_named(g, "value", fixed, group="subject", slope="time" if random_slope else None,
                        residual=residual, time="t" if residual != "iid" else None)
        s, b0 = fit.coef("time"), fit.coef("intercept")
        if slope_note and shape == "linear" and not arms:
            s = _summary_statistics_slope(s, g, fit.n_groups)
        v0 = fit.variance("subject")
        rows.append([el, b0["estimate"], s["estimate"], s["se"], s["df"], s["p"], np.nan, v0,
                     fit.variance("subject", "time"), v0 / (v0 + fit.sigma2), random_slope,
                     fit.n_groups, fit.n_obs, fit.residual, fit.rho, fit.lrt["p"] if fit.lrt else np.nan])
        for a in arms[1:]:
            c = fit.coef(f"time:arm[{a}]")
            arm_rows.append([el, arms[0], a, c["estimate"], c["se"], c["p"]])
    if not rows:
        raise ValueError("No element had enough observations from two or more people to fit.")
    table = pd.DataFrame(rows, columns=TABLE_COLUMNS)
    table["slope_q"] = fdr_bh(table["slope_p"].to_numpy())
    arms_df = pd.DataFrame(arm_rows, columns=["element", "reference", "arm", "slope_difference", "se", "p"])
    note = f"{shape} growth, {T['subject'].nunique()} subjects, random slope {random_slope}{slope_note}."
    return GrowthCurve(table, _per_subject(T), arms_df, note)


def _summary_statistics_slope(s: pd.Series, g: pd.DataFrame, n_groups: int) -> pd.Series:
    """The fallback slope's SE, df and p allowing for people's slopes to differ (module docstring)."""
    b = _per_subject(g)["slope"].dropna().to_numpy()
    if b.size < 2:
        return s
    se = max(float(s["se"]), float(b.std(ddof=1) / np.sqrt(b.size)))
    df = float(min(b.size, n_groups) - 1)
    t = float(s["estimate"]) / se
    return pd.Series({**s.to_dict(), "se": se, "df": df, "t": t, "p": float(2 * stats.t.sf(abs(t), df))})


def _per_subject(T: pd.DataFrame) -> pd.DataFrame:
    """Descriptive OLS slope per subject and element; makes no population claim."""
    def slope(g: pd.DataFrame) -> pd.Series:
        t, y = g["t"].to_numpy(float), g["value"].to_numpy(float)
        b = np.polyfit(t, y, 1)[0] if len(g) >= 3 and np.ptp(t) > 0 else np.nan
        return pd.Series({"slope": b, "n_sessions": len(g)})
    return (T.groupby(["subject", "element"], sort=False)[["t", "value"]].apply(slope).reset_index()
            .astype({"n_sessions": int}))
