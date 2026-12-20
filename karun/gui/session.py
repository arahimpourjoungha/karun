"""What the GUI knows about one working session, and which stage is ready for what.

Nothing here imports streamlit: the app keeps one :class:`Session` in its
session state and asks it what to show, so every transition (a new import
clearing the alignment and results built on the old data, a re-alignment
clearing results computed on the old features) is a plain method with a
unit test.

Messages
--------
Warnings and refusals from the package are the point of a design-first
pipeline, not noise to hide. :func:`capture` runs a call, records every warning
it issued and any exception it raised as a :class:`Message` with the text
unchanged, and never lets the exception escape, so the app can put the
package's own words on screen and in the report.
"""
from __future__ import annotations

import copy
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

import pandas as pd

from ..core import STREAM_COLUMNS, Study, empty
from ..design import DesignError, available, infer_design
from ..errors import InsufficientDataError

STAGES: tuple[tuple[str, str], ...] = (
    ("import", "Import"), ("map", "Map columns"), ("align", "Align"),
    ("design", "Design"), ("analyses", "Analyses"), ("report", "Report"),
)
"""Stage id and label, in pipeline order."""

Level = Literal["info", "warning", "error"]
State = Literal["done", "ready", "optional", "locked", "attention"]


@dataclass(frozen=True)
class Message:
    """One warning or exception, in the package's own words.

    ``kind`` says what an error means for the user: ``refused`` (the design
    cannot support the analysis), ``insufficient data`` (it can, but these
    data are too few) or ``error`` (bad input or a failure).
    """
    level: Level
    category: str
    text: str
    kind: str = ""

    @property
    def head(self) -> str:
        """``refused (DesignError)`` for an error, ``AlignmentWarning`` for a warning."""
        return f"{self.kind} ({self.category})" if self.level == "error" and self.kind else self.category

    def label(self) -> str:
        return f"{self.head}: {self.text}"


@dataclass
class Outcome:
    """The value a call returned, the warnings it issued, and the exception it raised (if any)."""
    value: Any = None
    messages: list[Message] = field(default_factory=list)
    error: Message | None = None

    @property
    def ok(self) -> bool:
        return self.error is None

    def all_messages(self) -> list[Message]:
        return self.messages + ([self.error] if self.error is not None else [])


def error_message(exc: BaseException) -> Message:
    """An exception as a :class:`Message`, classified as a refusal, too little data, or an error."""
    if isinstance(exc, DesignError):
        kind = "refused"
    elif isinstance(exc, InsufficientDataError):
        kind = "insufficient data"
    else:
        kind = "error"
    return Message("error", type(exc).__name__, str(exc), kind)


def capture(fn: Callable, *args, **kwargs) -> Outcome:
    """Call ``fn`` and keep its warnings and exception as messages, in order, without duplicates."""
    out = Outcome()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            out.value = fn(*args, **kwargs)
        except Exception as e:  # noqa: BLE001 -- shown to the user verbatim, never swallowed
            out.error = error_message(e)
    seen: set[tuple[str, str]] = set()
    for w in caught:
        key = (w.category.__name__, str(w.message))
        if key not in seen:
            seen.add(key)
            out.messages.append(Message("warning", *key))
    return out


@dataclass(frozen=True)
class StageStatus:
    state: State
    note: str


@dataclass
class Session:
    """One study moving through the pipeline.

    ``base`` is the study as imported (streams not yet aligned); ``study`` is
    what analyses run on: a copy of ``base`` plus the aligned features, or
    ``base`` itself when it has no streams to align. Keeping them apart lets
    alignment be re-run with other rules without stacking a second copy of
    every feature onto the first.
    """
    source: str = ""
    base: Study | None = None
    study: Study | None = None
    import_messages: list[Message] = field(default_factory=list)
    import_tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    inputs: Any = None
    preset: str = ""
    mappings: dict = field(default_factory=dict)
    mapping_confirmed: bool = False
    mapping_messages: list[Message] = field(default_factory=list)
    catalogue: dict = field(default_factory=dict)
    rules: dict[str, str] = field(default_factory=dict)
    alignment: Any = None
    align_messages: list[Message] = field(default_factory=list)
    declared_design: str | None = None
    results: list = field(default_factory=list)
    report_built: bool = False
    figures: dict[str, bytes] = field(default_factory=dict)
    version: int = 0

    # ---- transitions --------------------------------------------------------------------------------------
    def set_import(self, base: Study, *, source: str, messages: list[Message] = (), tables: dict | None = None,
                   inputs: Any = None, catalogue: dict | None = None, mappings: dict | None = None,
                   preset: str = "") -> None:
        """A newly imported study: everything derived from the previous one is dropped."""
        self.source, self.base, self.inputs = source, base, inputs
        self.mappings, self.preset = dict(mappings or {}), preset
        self.import_messages, self.import_tables = list(messages), dict(tables or {})
        self.catalogue = dict(catalogue or {})
        self.mapping_confirmed, self.mapping_messages = False, []
        self.rules, self.declared_design = {}, None
        self.results, self.report_built = [], False
        self._reset_alignment()

    def replace_streams(self, streams: pd.DataFrame, messages: list[Message] = (), *, mappings: dict | None = None,
                        preset: str | None = None) -> None:
        """Streams re-read with a corrected mapping or item catalogue; the alignment must be redone."""
        if self.base is None:
            raise RuntimeError("nothing imported yet")
        if mappings is not None:
            self.mappings = dict(mappings)
        if preset is not None:
            self.preset = preset
        self.base.streams = empty(STREAM_COLUMNS)
        if len(streams):
            self.base.add_streams(streams)
        self.mapping_confirmed, self.mapping_messages = True, list(messages)
        self.results, self.report_built = [], False
        self._reset_alignment()

    def set_catalogue(self, catalogue: dict) -> None:
        """New EMA item declarations change default rules, so any alignment is out of date."""
        self.catalogue = dict(catalogue)
        self._reset_alignment()

    def run_alignment(self, rules: dict[str, str] | None = None) -> Outcome:
        """Align ``base``'s streams onto its sessions with ``rules`` (overrides of the defaults)."""
        from ..align import align
        if self.base is None:
            raise RuntimeError("nothing imported yet")
        self.rules = dict(rules or {})
        study = copy.deepcopy(self.base)
        out = capture(align, study, rules=self.rules, items=self.catalogue or None, add=True)
        self.align_messages = out.all_messages()
        self.figures.pop("coverage", None)
        if out.ok:
            self.alignment, self.study = out.value, study
        else:
            self.alignment, self.study = None, None
        self.results, self.report_built = [], False
        self.version += 1
        return out

    def declare_design(self, design_id: str | None) -> Outcome:
        """Declare (or, with None, stop declaring) the design; the outcome says whether the data support it."""
        self.declared_design = design_id or None
        for s in (self.base, self.study):
            if s is not None:
                if self.declared_design is None:
                    s.meta.pop("design", None)
                else:
                    s.meta["design"] = self.declared_design
        self.version += 1
        return self.design()

    def add_result(self, result) -> None:
        self.results.append(result)
        self.report_built = False

    def _reset_alignment(self) -> None:
        self.alignment, self.align_messages = None, []
        self.figures.pop("coverage", None)
        needs = self.base is not None and len(self.base.streams) > 0
        self.study = None if needs or self.base is None else copy.deepcopy(self.base)
        if self.study is not None and self.declared_design:
            self.study.meta["design"] = self.declared_design
        self.version += 1

    # ---- views --------------------------------------------------------------------------------------------
    @property
    def has_streams(self) -> bool:
        return self.base is not None and len(self.base.streams) > 0

    @property
    def has_files_to_map(self) -> bool:
        return bool(getattr(self.inputs, "wristband", None) or getattr(self.inputs, "ema", None))

    def design(self) -> Outcome:
        """The inferred (or declared) design of the analysis study, as an outcome."""
        s = self.study if self.study is not None else self.base
        if s is None:
            return Outcome(error=Message("error", "RuntimeError", "nothing imported yet", "error"))
        return capture(infer_design, s)

    def available(self) -> pd.DataFrame:
        """The design gate's catalogue for the analysis study: ok, and the reason either way."""
        return available(self.study) if self.study is not None else pd.DataFrame()

    def status(self, stage: str) -> StageStatus:
        """Where ``stage`` stands, with a one-line note for the left rail."""
        if stage == "import":
            if self.base is None:
                return StageStatus("ready", "load the demo or your files")
            return StageStatus("done", f"{len(self.base.subjects)} subjects ({self.source})")
        if self.base is None:
            return StageStatus("locked", "import data first")
        if stage == "map":
            if not self.has_files_to_map:
                return StageStatus("optional", "no vendor files to map")
            return StageStatus("done", "mapping applied") if self.mapping_confirmed else \
                StageStatus("ready", "check the proposed mapping")
        if stage == "align":
            if not self.has_streams:
                return StageStatus("optional", "no streams to align")
            if self.alignment is None:
                if any(m.level == "error" for m in self.align_messages):
                    return StageStatus("attention", "alignment failed")
                return StageStatus("ready", "choose rules and run")
            return StageStatus("done", f"{self.alignment.features['measure'].nunique()} features aligned")
        if self.study is None:
            return StageStatus("locked", "run the alignment first")
        if stage == "design":
            d = self.design()
            if not d.ok:
                return StageStatus("attention", "design refused")
            return StageStatus("done", f"{d.value.id}{' (declared)' if d.value.declared else ''}")
        if stage == "analyses":
            if not self.design().ok:
                return StageStatus("locked", "resolve the design first")
            n = len(self.results)
            return StageStatus("done", f"{n} run") if n else StageStatus("ready", "choose an analysis")
        if stage == "report":
            if not self.results and self.alignment is None:
                return StageStatus("ready", "nothing to report yet")
            return StageStatus("done", "report built") if self.report_built else StageStatus("ready", "build it")
        raise KeyError(f"unknown stage {stage!r}; stages: {[s for s, _ in STAGES]}")


__all__ = ["Message", "Outcome", "STAGES", "Session", "StageStatus", "capture", "error_message"]
