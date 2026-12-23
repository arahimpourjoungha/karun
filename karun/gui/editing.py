"""Editable tables and back: column mappings, the EMA item catalogue, alignment rules.

The app shows each of these as a table the user edits in place; the
functions here turn the table into the package's own objects, so every
correction goes through the same validation the Python API applies
(:meth:`ColumnMapping.set`, :class:`EMAItem`, :func:`karun.align.rule`).
"""
from __future__ import annotations

import copy
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from ..align import effective_default, rule
from ..core import Study
from ..io import EMAItem, item_catalogue
from ..io.wristband import BrandPreset, ColumnMapping

MAPPING_COLUMNS = ["kind", "source", "role", "measure", "scale", "confidence"]
CATALOGUE_COLUMNS = ["item", "direction", "scale_low", "scale_high", "default_rule", "description"]
RULE_COLUMNS = ["modality", "measure", "readings", "default_rule", "rule"]


def _blank(v) -> bool:
    return v is None or (isinstance(v, float) and np.isnan(v)) or (isinstance(v, str) and not v.strip()) \
        or v is pd.NA


# ---- column mappings ----------------------------------------------------------------------------------------

def mapping_frame(mapping: ColumnMapping) -> pd.DataFrame:
    """The mapping as an editable table (``measure`` blank where there is none)."""
    df = mapping.to_frame()
    df["measure"] = df["measure"].astype(object).where(df["measure"].notna(), "")
    return df[MAPPING_COLUMNS]


def apply_mapping_edits(mapping: ColumnMapping, edited: pd.DataFrame) -> ColumnMapping:
    """A copy of ``mapping`` with every row of ``edited`` that differs applied through :meth:`ColumnMapping.set`.

    Rows are matched by ``source``. A changed row is applied whole (role,
    measure and scale), so the result is the table the user sees; the
    mapping's own rules still hold (one time column, a measure needs a name).

    Raises
    ------
    ValueError, KeyError
        As :meth:`ColumnMapping.set` does: a measure without a name, an
        unknown role, a source that is not in the mapping.
    """
    out = copy.deepcopy(mapping)
    before = mapping_frame(mapping).set_index(["kind", "source"])
    for row in edited.to_dict("records"):
        src = row["source"]
        old = before.loc[(row["kind"], src)]
        measure = None if _blank(row.get("measure")) else str(row["measure"]).strip()
        scale = 1.0 if _blank(row.get("scale")) else float(row["scale"])
        role = str(row["role"])
        if (role, measure or "", scale) == (old["role"], old["measure"] or "", float(old["scale"])):
            continue
        out.set(src, role=role, measure=measure if role == "measure" else None, scale=scale)
    return out


def combined_preset(mappings: Mapping[str, ColumnMapping], id: str, name: str | None = None, *,
                    verified: bool = False, notes: str = "") -> BrandPreset:
    """One preset holding every group's measure columns and time/subject columns.

    A vendor export is often several files with different headers; the
    preset saved for it must recognise all of them.
    """
    if not mappings:
        raise ValueError("there is no mapping to save")
    parts = [m.to_preset(id, name, verified=verified, notes=notes) for m in mappings.values()]
    layouts = {p.layout for p in parts}
    if len(layouts) > 1:
        raise ValueError(f"the mappings mix layouts {sorted(layouts)}; save them as separate presets")
    columns: dict = {}
    for p in parts:
        columns.update(p.columns)
    first = parts[0]
    return BrandPreset(id=id, name=name or id, layout=first.layout, verified=verified, columns=columns,
                       time_aliases=tuple(dict.fromkeys(a for p in parts for a in p.time_aliases)),
                       subject_aliases=tuple(dict.fromkeys(a for p in parts for a in p.subject_aliases)),
                       notes=notes)


# ---- the EMA item catalogue ---------------------------------------------------------------------------------

def catalogue_frame(catalogue: Mapping[str, EMAItem], items: Sequence[str]) -> pd.DataFrame:
    """The declarations of ``items`` (the EMA measures present) as an editable table.

    Items the catalogue does not know appear with direction ``unknown`` and
    the ``nearest`` rule, which is what alignment would give them.
    """
    rows = []
    for name in items:
        it = catalogue.get(name, EMAItem(name))
        lo, hi = it.scale if it.scale is not None else (np.nan, np.nan)
        rows.append({"item": name, "direction": it.direction, "scale_low": lo, "scale_high": hi,
                     "default_rule": it.default_rule, "description": it.description})
    return pd.DataFrame(rows, columns=CATALOGUE_COLUMNS)


def catalogue_from_frame(edited: pd.DataFrame, base: Mapping[str, EMAItem] | None = None) -> dict[str, EMAItem]:
    """The catalogue with the table's items declared as edited.

    A scale needs both ends; with either blank it is left undeclared (missing
    codes are then recognised by magnitude). Rules are checked against the
    alignment catalogue here, not at alignment time.

    Raises
    ------
    ValueError
        An unknown direction, a scale whose low end is not below its high
        end; KeyError for an unknown rule.
    """
    declared = {}
    for row in edited.to_dict("records"):
        name = str(row["item"])
        lo, hi = row.get("scale_low"), row.get("scale_high")
        scale = None
        if not (_blank(lo) or _blank(hi)):
            scale = (float(lo), float(hi))
            if scale[0] >= scale[1]:
                raise ValueError(f"{name}: scale low ({scale[0]:g}) must be below high ({scale[1]:g})")
        rule_id = str(row.get("default_rule") or "nearest")
        rule(rule_id)
        declared[name] = EMAItem(name, str(row.get("direction") or "unknown"), scale, rule_id,
                                 "" if _blank(row.get("description")) else str(row["description"]))
    return item_catalogue(declared, base=base)


# ---- alignment rules -------------------------------------------------------------------------------------

def rule_frame(study: Study, catalogue: Mapping[str, EMAItem] | None = None,
               rules: Mapping[str, str] | None = None) -> pd.DataFrame:
    """One row per stream measure: readings, the default rule, and the rule chosen (the default unless overridden)."""
    rules = rules or {}
    if not len(study.streams):
        return pd.DataFrame(columns=RULE_COLUMNS)
    rows = []
    for (modality, measure), g in study.streams.groupby(["modality", "measure"]):
        k = len(g)
        d = effective_default(modality, measure, g, study.sessions, catalogue or None)
        chosen = rules.get(f"{modality}:{measure}", rules.get(measure, d))
        rows.append({"modality": modality, "measure": measure, "readings": int(k), "default_rule": d,
                     "rule": chosen})
    return pd.DataFrame(rows, columns=RULE_COLUMNS)


def rules_from_frame(edited: pd.DataFrame) -> dict[str, str]:
    """``{"modality:measure": rule}`` for every row whose rule differs from its default.

    Raises
    ------
    KeyError
        A rule that is not in :data:`karun.align.RULES`.
    """
    out = {}
    for row in edited.to_dict("records"):
        r = str(row["rule"])
        rule(r)
        if r != row["default_rule"]:
            out[f"{row['modality']}:{row['measure']}"] = r
    return out


__all__ = ["CATALOGUE_COLUMNS", "MAPPING_COLUMNS", "RULE_COLUMNS", "apply_mapping_edits", "catalogue_frame", "combined_preset",
           "catalogue_from_frame", "mapping_frame", "rule_frame", "rules_from_frame"]
