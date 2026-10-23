"""Comparing effect sizes across domains: brain, cognition, EMA, physiology, clinical.

The question "did treatment move the brain more than behaviour?" needs one
metric across domains and a fair yardstick for each. Within-person Hedges'
g from :func:`~precisionwear.intervention.phase_effects` is that metric for
every measure observed in many sessions; the yardstick is the permutation
baseline, because the ``|g|`` that noise produces depends on how many
sessions each measure has, and domains differ in that.

Clinical rating scales are different in kind. A pre and a post score give a
change but no within-person spread, so no g exists; the change is expressed in
units of the scale's normative SD instead. Those numbers have a different
denominator, so they are returned in their own table and never ranked against g.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

import pandas as pd

from ..core import Study

DEFAULT_DOMAINS: dict[str, str] = {"fnirs": "brain", "eeg": "brain", "behaviour": "cognition", "ema": "EMA",
                                   "wristband": "physiology"}


@dataclass
class DomainComparison:
    """Effect sizes by domain.

    Attributes
    ----------
    effects : DataFrame
        The input rows with a ``domain`` column.
    summary : DataFrame
        Per subject x domain (and subject ``"all"`` pooling people): n_measures,
        median_abs_g, median_null_abs_g, median_excess_abs_g, n_p (permutation
        p below ``alpha``), expected_n_p (``alpha * n_measures``, the count
        noise alone gives), n_ci_excludes_0 and max_abs_g. Domains are
        compared on median_excess_abs_g and on n_p against expected_n_p.
    clinical : DataFrame or None
        Pre/post change in normative-SD units (:func:`clinical_change`). A
        different metric, kept apart on purpose.
    """
    effects: pd.DataFrame
    summary: pd.DataFrame
    clinical: pd.DataFrame | None = None


def domain_comparison(effects: pd.DataFrame, *, domains: Mapping[str, str] | Callable[[pd.Series], str] | None = None,
                      clinical: pd.DataFrame | None = None, alpha: float = 0.05) -> DomainComparison:
    """Summarise within-person effect sizes per domain against their permutation baselines.

    What it can conclude: whether the measures of one domain changed more
    between phases than chance relabelling of the same sessions predicts, and
    how that excess compares between domains on one scale. What it cannot:
    a larger excess in one domain is not evidence that the treatment acts
    more on it -- domains differ in reliability (an unreliable measure has a
    large SD and so a small g for the same true change) and the time confound
    applies to every domain alike. Median ``|g|`` discards direction by
    design; signed effects are in ``effects``.

    Parameters
    ----------
    effects : DataFrame
        Output of :func:`~precisionwear.intervention.phase_effects`.
    domains : mapping or callable, optional
        Modality -> domain name, or a function of an effects row returning the
        domain (to split one modality, e.g. EMA mood vs EMA sleep). Default
        :data:`DEFAULT_DOMAINS`; unmapped modalities keep their own name.
    clinical : DataFrame, optional
        Output of :func:`clinical_change`, attached unchanged.
    alpha : float
    """
    E = effects.copy()
    if callable(domains):
        E["domain"] = E.apply(domains, axis=1)
    else:
        mapping = DEFAULT_DOMAINS if domains is None else dict(domains)
        E["domain"] = E["modality"].map(lambda m: mapping.get(m, m))
    E["ci_excludes_0"] = (E["g_low"] > 0) | (E["g_high"] < 0)
    pooled = E.assign(subject="all")
    summary = (pd.concat([E, pooled]).groupby(["subject", "domain"], sort=True)
               .agg(n_measures=("abs_g", "size"), median_abs_g=("abs_g", "median"),
                    median_null_abs_g=("null_abs_g", "median"), median_excess_abs_g=("excess_abs_g", "median"),
                    n_p=("p_perm", lambda p: int((p < alpha).sum())), n_ci_excludes_0=("ci_excludes_0", "sum"),
                    max_abs_g=("abs_g", "max"))
               .reset_index())
    summary["expected_n_p"] = alpha * summary["n_measures"]
    return DomainComparison(E, summary, clinical)


def clinical_change(scores: pd.DataFrame | Study, *, pre: str = "pre", post: str = "post",
                    scale_sd: float | Mapping[str, float] = 10.0) -> pd.DataFrame:
    """Pre-to-post change on clinical scales, in normative-SD units.

    With one score before and one after, there is no within-person SD to
    standardise by, so the change is divided by the scale's normative SD
    (10 for T scores, 15 for IQ-type scores, or per scale via a mapping).
    This is a between-person yardstick: it says how large the change is
    relative to how much people differ on the scale, which is a different
    question from g's "relative to how much this person varies from session
    to session". It carries no uncertainty -- measurement error of a single
    administration is not estimable from two scores -- so compare it with the
    scale's published reliable-change index rather than with g.

    Parameters
    ----------
    scores : DataFrame or Study
        Long table with subject, scale, time, score; or a Study whose
        ``features`` hold the scales under modality ``"clinical"`` (measure =
        scale) and whose ``sessions.phase`` marks the pre and post sessions.
    pre, post : str
        Labels of ``time`` (or ``phase``).
    scale_sd : float or mapping

    Returns
    -------
    DataFrame
        subject, scale, pre, post, change (post - pre, sign as measured),
        change_sd_units, metric.
    """
    if isinstance(scores, Study):
        f = scores.features[scores.features["modality"] == "clinical"]
        s = scores.sessions.drop_duplicates(["subject", "session"])[["subject", "session", "phase"]]
        scores = (f.merge(s, on=["subject", "session"])
                  .rename(columns={"measure": "scale", "phase": "time", "value": "score"}))
    need = {"subject", "scale", "time", "score"}
    if missing := need - set(scores.columns):
        raise ValueError(f"clinical scores need columns {sorted(need)}; missing {sorted(missing)}.")
    W = (scores[scores["time"].isin([pre, post])]
         .pivot_table(index=["subject", "scale"], columns="time", values="score", aggfunc="mean"))
    if pre not in W or post not in W:
        raise ValueError(f"Need scores at both {pre!r} and {post!r}.")
    W = W[[pre, post]].dropna().rename(columns={pre: "pre", post: "post"}).reset_index()
    W.columns.name = None
    sd = W["scale"].map(scale_sd) if isinstance(scale_sd, Mapping) else pd.Series(float(scale_sd), index=W.index)
    if sd.isna().any():
        raise ValueError(f"No normative SD given for scale(s) {sorted(W.loc[sd.isna(), 'scale'].unique())}.")
    W["change"] = W["post"] - W["pre"]
    W["change_sd_units"] = W["change"] / sd.to_numpy(float)
    W["metric"] = "pre/post change / normative SD"
    return W
