"""Intraindividual variability: how far a person ranges, and how they get there.

Two families of description, and the difference is the point:

order-free     mean, iSD, iCV, skewness, kurtosis. Properties of the
               distribution of a person's values; shuffling the sessions
               leaves them unchanged.
order-bearing  MSSD, RMSSD ("instability"), RMSSD/iSD, lag-1
               autocorrelation (inertia) and the probability of acute change.
               Properties of succession; shuffling destroys them.

Slow drift and rapid alternation between the same extremes have the same
iSD and very different RMSSD, so a dispersion statistic alone cannot say
whether a person is unstable or merely changing.

Successive differences assume successive sessions. When the session order
has gaps (session 3 missing between 2 and 4), a difference spans two steps
and inflates MSSD for a drifting series; ``n_gaps`` reports how many
successive pairs do, and a :class:`SessionGapWarning` is raised.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from wnirs.analysis import iv_metrics as _iv_metrics

from ..core import Study
from ..errors import PrecisionwearWarning
from ._gated import gated_maps
from .data import Source

ORDER_FREE = ["mean", "isd", "icv", "skew", "kurtosis"]
ORDER_BEARING = ["mssd", "rmssd", "rmssd_isd_ratio", "ar1", "pac"]
RENAME = {"Subject": "subject", "Task": "task", "Element": "element", "nSessions": "n_sessions",
          "iMean": "mean", "iSD": "isd", "iCV": "icv", "iSkew": "skew", "iKurtosis": "kurtosis",
          "MSSD": "mssd", "RMSSD": "rmssd", "RMSSD_iSD_ratio": "rmssd_isd_ratio", "AR1": "ar1", "PAC": "pac"}


class SessionGapWarning(PrecisionwearWarning):
    """A successive-difference statistic spans missing sessions."""


def iv_metrics(study: Study, source: Source, *, task: str | None = None, acute_sd: float = 2.0,
               override: bool = False) -> pd.DataFrame:
    """Order-free and order-bearing variability per subject and element.

    Parameters
    ----------
    acute_sd : float
        A successive jump counts as acute when it is more than this many SDs
        of the successive differences from their mean.

    Returns
    -------
    DataFrame
        subject, task, element, n_sessions, n_gaps, then the order-free
        columns (``ORDER_FREE``) and the order-bearing ones (``ORDER_BEARING``).
        ``attrs['order_free']`` / ``attrs['order_bearing']`` name the families.
    """
    maps, labels, _ = gated_maps(study, source, "iv_metrics", task=task, override=override)
    out = _iv_metrics(maps, acute_sd=acute_sd).rename(columns=RENAME)
    out["element"] = np.asarray(labels, dtype=object)[out["element"].to_numpy(int) - 1]
    order = pd.DataFrame({"subject": [m.subject for m in maps], "order": [m.order for m in maps]})
    gaps = order.groupby("subject")["order"].agg(lambda o: int((np.diff(np.sort(o.to_numpy(float))) > 1).sum()))
    out.insert(4, "n_gaps", out["subject"].map(gaps).fillna(0).astype(int))
    if (gaps > 0).any():
        warnings.warn(f"Session order has gaps for {', '.join(gaps.index[gaps > 0])}: successive differences "
                      "there span missing sessions (see n_gaps).", SessionGapWarning, stacklevel=2)
    out.attrs.update(order_free=ORDER_FREE, order_bearing=ORDER_BEARING)
    return out[["subject", "task", "element", "n_sessions", "n_gaps", *ORDER_FREE, *ORDER_BEARING]]
