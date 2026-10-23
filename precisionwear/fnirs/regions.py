"""Prefrontal subregions: which channel belongs where, and region summaries that know when to abstain.

The region table (``precisionwear/data/channel_mni_pfc.csv``) gives each long
channel's source-detector pair, MNI coordinates, hemisphere and refined
prefrontal region. Channels are matched to a recording's layout **by
source-detector pair**, never by channel number: channel numbering differs
between layouts and software, a pair does not.

A region value is the mean over the region's *usable* channels (finite value
and, when given, passing QC). With too few of them the region is reported as
missing rather than as the value of whichever channel happened to survive: a
"dlPFC" estimate from one channel is a channel estimate with a region's name,
and its reliability across sessions would be that of a single channel.
"""
from __future__ import annotations

import re
from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd

_ABBREV = re.compile(r"\(([^)/]+)")


def region_table(path: str | Path | None = None) -> pd.DataFrame:
    """The channel-to-region table, with a short ``Region`` key added.

    ``Region`` is the abbreviation in the region name's parentheses (its first
    part when there are alternatives: ``"Ventrolateral PFC (vlPFC/IFG)"`` ->
    ``vlPFC``); ``RegionName`` keeps the full name.
    """
    if path is None:
        with resources.as_file(resources.files("precisionwear") / "data" / "channel_mni_pfc.csv") as f:
            t = pd.read_csv(f)
    else:
        t = pd.read_csv(path)
    missing = {"SourceID", "DetectorID", "Hemisphere", "RefinedRegion"} - set(t.columns)
    if missing:
        raise ValueError(f"region table is missing column(s) {sorted(missing)}")
    name = t["RefinedRegion"].astype(str).str.strip()
    abbrev = name.str.extract(_ABBREV)[0].str.strip()
    return t.assign(RegionName=name, Region=abbrev.fillna(name.str.replace(r"\W+", "_", regex=True)),
                    Hemisphere=t["Hemisphere"].astype(str).str.strip().str.upper())


def assign_regions(layout: pd.DataFrame, table: pd.DataFrame | None = None) -> pd.DataFrame:
    """Region of every channel of a wnirs layout (columns ``S``, ``D``, optional ``Type``).

    Returns one row per layout channel, in layout order: ``index`` (0-based
    position), ``S``, ``D``, ``Region``, ``Hemisphere``, ``RegionName``.
    Short-separation channels (``Type == 2``) and pairs absent from the table
    get no region: a short channel measures scalp, not cortex.
    """
    t = region_table() if table is None else table
    lut = t.drop_duplicates(["SourceID", "DetectorID"]).set_index(["SourceID", "DetectorID"])
    pairs = pd.MultiIndex.from_arrays([layout["S"].astype(int).to_numpy(), layout["D"].astype(int).to_numpy()])
    hit = lut.reindex(pairs)[["Region", "Hemisphere", "RegionName"]].reset_index(drop=True)
    if "Type" in layout:
        hit.loc[layout["Type"].to_numpy() == 2, :] = np.nan
    return pd.concat([pd.DataFrame({"index": np.arange(len(layout)), "S": pairs.get_level_values(0),
                                    "D": pairs.get_level_values(1)}), hit], axis=1)


def region_summary(values: np.ndarray, regions: pd.DataFrame, *, usable: np.ndarray | None = None,
                   min_channels: int = 2, lateral: bool = True, bilateral: bool = True) -> pd.DataFrame:
    """Mean of per-channel ``values`` within each region.

    Parameters
    ----------
    values
        One number per layout channel (same order as ``regions``).
    regions
        From :func:`assign_regions`.
    usable
        Boolean per channel; channels failing it are excluded. Non-finite
        values are always excluded.
    min_channels
        Fewest usable channels a region needs to get a value.
    lateral, bilateral
        Report ``L_<region>`` / ``R_<region>`` and/or the region over both
        hemispheres.

    Returns
    -------
    DataFrame
        ``key`` (``L_dlPFC``, ``dlPFC``), ``region``, ``hemisphere``
        (``L``/``R``/``both``), ``value``, ``n_usable``, ``n_channels``.
        ``value`` is NaN when ``n_usable < min_channels``.
    """
    v = np.asarray(values, float)
    if v.shape != (len(regions),):
        raise ValueError(f"values has shape {v.shape}; the layout has {len(regions)} channels")
    ok = np.isfinite(v) & (np.ones(v.size, bool) if usable is None else np.asarray(usable, bool))
    r = regions.assign(value=v, ok=ok).dropna(subset=["Region"])
    groups = []
    if lateral:
        groups.append(r.assign(key=r.Hemisphere + "_" + r.Region, hemisphere=r.Hemisphere))
    if bilateral:
        groups.append(r.assign(key=r.Region, hemisphere="both"))
    if not groups:
        raise ValueError("at least one of lateral and bilateral must be True")
    g = pd.concat(groups, ignore_index=True)
    out = g.groupby(["key", "Region", "hemisphere"], sort=True).apply(
        lambda d: pd.Series({"value": d.loc[d.ok, "value"].mean(), "n_usable": int(d.ok.sum()),
                             "n_channels": len(d)}), include_groups=False).reset_index()
    out = out.rename(columns={"Region": "region"})
    out.loc[out.n_usable < min_channels, "value"] = np.nan
    return out.astype({"n_usable": int, "n_channels": int})
