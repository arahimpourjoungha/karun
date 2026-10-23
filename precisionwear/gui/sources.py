"""Getting a study into the GUI: the simulator demo, or a folder (or upload) of device exports.

Expected folder layout (every part optional except a session time base)::

    participants.csv                  subject, group
    sessions.csv                      subject, session, start, end[, task, phase]
    protocol.csv                      subject, switch_session  (first treatment session)
    <subject>/wristband/*.csv         wristband exports, one or more files per subject
    <subject>/ema/*.csv               EMA export (generic or REDCap-style)
    <subject>/**/*_SensorData_*.csv   fNIRS headband recordings
    <subject>/**/OpenBCI-RAW-*.txt    OpenBCI EEG recordings

The sessions every stream is aligned to come from the fNIRS recordings (each
carries subject, session, task and clock time) or, without them, from
``sessions.csv``. EEG files carry only a clock time and join the session whose
task started within a minute of the recording.

Wristband files are grouped by their header, since a vendor export is usually
one file per measure with its own columns: each group gets one proposed column
mapping (:func:`propose_mappings`), which the user corrects before the
streams are read (:func:`read_streams`).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from ..core import STREAM_COLUMNS, Study, empty
from ..io import EMAItem, item_catalogue
from ..io.wristband import ColumnMapping, propose_mapping
from .session import Message, Outcome, capture

DEMO_ITEMS: dict[str, EMAItem] = item_catalogue({
    "happy": EMAItem("happy", "higher_better", (1, 7), "same_day_mean"),
    "sad": EMAItem("sad", "higher_worse", (1, 7), "same_day_mean"),
    "stressed": EMAItem("stressed", "higher_worse", (1, 7), "nearest"),
    "relaxed": EMAItem("relaxed", "higher_better", (1, 7), "nearest"),
    "energetic": EMAItem("energetic", "higher_better", (1, 5), "same_day_mean"),
    "tired": EMAItem("tired", "higher_worse", (1, 5), "same_day_mean"),
})
"""The demo questionnaire as its study team would declare it: direction, scale and alignment rule per item."""

DEMO_PRESET = "fitbit"
"""The simulator writes wristband exports in the Fitbit-style layout."""


# ---- the simulator demo -------------------------------------------------------------------------------------

@dataclass(frozen=True)
class DemoOptions:
    """The few knobs the demo exposes.

    ``staggered`` spreads the switch to treatment over sessions (a multiple
    baseline, which lets treatment be separated from time); otherwise every
    subject switches halfway, and treatment is confounded with time.
    ``exports`` writes wristband and EMA as vendor files and reads them back,
    so the column-mapping stage has real headers to work on; brain features
    stay as simulated.
    """
    n_subjects: int = 8
    n_sessions: int = 12
    staggered: bool = True
    seed: int = 7
    exports: bool = False


def demo_config(options: DemoOptions):
    """The simulator's demo preset (every effect planted) at the chosen size and design."""
    from ..simulate import demo_config as preset
    cfg = preset(n_subjects=options.n_subjects, n_sessions=options.n_sessions, seed=options.seed)
    if not options.staggered:
        cfg.design.stagger = None
        cfg.design.n_baseline = max(1, options.n_sessions // 2)
    return cfg


def simulate_demo(options: DemoOptions) -> Study:
    """A simulated study with streams, features and maps (no planted truth: the GUI analyses data)."""
    from ..simulate import simulate_study
    return simulate_study(demo_config(options)).study


def demo_exports(options: DemoOptions, folder: str | Path) -> tuple[Study, "Inputs"]:
    """The demo with its wristband and EMA streams written as device exports under ``folder``.

    Returns the study without streams (sessions, participants, brain features
    and maps as simulated) and the inventory of the written files.
    """
    from ..simulate import simulate_study
    sim = simulate_study(demo_config(options))
    sim.write_raw(folder, modalities=("wristband", "ema"))
    study = copy.deepcopy(sim.study)
    study.streams = empty(STREAM_COLUMNS)
    return study, discover(folder, preset=DEMO_PRESET)


# ---- files ----------------------------------------------------------------------------------------------------

@dataclass
class Inputs:
    """The files an import found, by kind."""
    root: Path | None = None
    participants: Path | None = None
    sessions: Path | None = None
    protocol: Path | None = None
    wristband: list[Path] = field(default_factory=list)
    ema: list[Path] = field(default_factory=list)
    fnirs: list[Path] = field(default_factory=list)
    eeg: list[Path] = field(default_factory=list)
    preset: str = "generic_wide"

    def table(self) -> pd.DataFrame:
        """One row per kind of file: how many, and the first one (relative to the root)."""
        rows = []
        for kind in ("participants", "sessions", "protocol", "wristband", "ema", "fnirs", "eeg"):
            v = getattr(self, kind)
            files = [] if v is None else (v if isinstance(v, list) else [v])
            rows.append({"kind": kind, "files": len(files), "example": self.relative(files[0]) if files else ""})
        return pd.DataFrame(rows)

    def relative(self, path: Path) -> str:
        if self.root is not None and Path(path).is_relative_to(self.root):
            return str(Path(path).relative_to(self.root))
        return Path(path).name

    @property
    def empty(self) -> bool:
        return not (self.wristband or self.ema or self.fnirs or self.eeg or self.sessions)


def _visible(paths) -> list[Path]:
    return sorted(p for p in paths if p.is_file() and not p.name.startswith((".", "~$")))


def discover(folder: str | Path, *, preset: str = "generic_wide") -> Inputs:
    """Inventory of the study files under ``folder`` (see the module notes for the layout)."""
    root = Path(folder).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"not a folder: {root}")

    def top(name: str) -> Path | None:
        p = root / name
        return p if p.is_file() else None

    return Inputs(root=root, participants=top("participants.csv"), sessions=top("sessions.csv"),
                  protocol=top("protocol.csv"),
                  wristband=_visible(root.glob("**/wristband/**/*.csv")),
                  ema=_visible(root.glob("**/ema/**/*.csv")),
                  fnirs=_visible(root.glob("**/*_SensorData_*.csv")),
                  eeg=_visible(root.glob("**/OpenBCI-RAW-*.txt")), preset=preset)


UPLOAD_KINDS = ("wristband", "ema", "participants", "sessions", "protocol")


def save_uploads(dest: str | Path, uploads: Mapping[str, Sequence[tuple[str, bytes]]]) -> Inputs:
    """Write uploaded files under ``dest`` in the folder layout and inventory them.

    Wristband and EMA uploads land in ``uploads/wristband`` and
    ``uploads/ema``; their subject comes from the file name (e.g.
    ``1001_heart_rate.csv``), a subject column, or the subject the user types.
    """
    root = Path(dest)
    for kind, files in uploads.items():
        if kind not in UPLOAD_KINDS:
            raise ValueError(f"unknown upload kind {kind!r}; expected one of {UPLOAD_KINDS}")
        for name, data in files:
            name = Path(name).name
            target = root / f"{kind}.csv" if kind in ("participants", "sessions", "protocol") \
                else root / "uploads" / kind / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    inv = discover(root)
    inv.fnirs, inv.eeg = [], []
    return inv


# ---- the session time base: fNIRS, sessions.csv, EEG, participants, phases ---------------------------------

@dataclass(frozen=True)
class EEGOptions:
    """How OpenBCI channels are named: a montage and the electrode labels in board order."""
    montage: str = "10-20"
    channels: tuple[str, ...] = ("Fp1", "Fp2", "C3", "C4", "P7", "P8", "O1", "O2")
    tolerance: str = "1min"


def build_base(inputs: Inputs, eeg_options: EEGOptions = EEGOptions()) -> tuple[Study, dict[str, pd.DataFrame]]:
    """Sessions, participants, phases, fNIRS and EEG features from ``inputs``; streams are read later.

    Raises
    ------
    ValueError
        No session time base: neither fNIRS recordings nor ``sessions.csv``.
    """
    from .. import fnirs
    tables: dict[str, pd.DataFrame] = {}
    if inputs.fnirs:
        processed = fnirs.process_recordings(inputs.fnirs, contrasts=[fnirs.TASK_CONTRAST], chromophores=("HbO",))
        study = processed.study
        log = processed.log.assign(file=[inputs.relative(Path(f)) for f in processed.log["file"]])
        tables["fNIRS processing log"] = log
    elif inputs.sessions is not None:
        study = Study(sessions=pd.read_csv(inputs.sessions, dtype={"subject": str, "session": str}))
    else:
        raise ValueError("No session time base: streams are aligned to sessions, and the import found neither "
                         "fNIRS recordings nor a sessions.csv (subject, session, start, end[, task, phase]).")
    if inputs.sessions is not None and inputs.fnirs:
        study.sessions = _merge_phase(study.sessions, pd.read_csv(inputs.sessions, dtype={"subject": str,
                                                                                          "session": str}))
    if inputs.participants is not None:
        study.participants = pd.read_csv(inputs.participants, dtype={"subject": str})
    if inputs.protocol is not None:
        study.sessions = assign_phase(study.sessions, pd.read_csv(inputs.protocol, dtype={"subject": str}))
    if inputs.eeg:
        study, matched = add_eeg(study, inputs.eeg, eeg_options)
        tables["EEG files"] = matched.assign(file=[inputs.relative(Path(f)) for f in matched["file"]])
    return study, tables


def _merge_phase(sessions: pd.DataFrame, declared: pd.DataFrame) -> pd.DataFrame:
    if "phase" not in declared:
        return sessions
    phase = declared.drop_duplicates(["subject", "session"]).set_index(["subject", "session"])["phase"]
    key = pd.MultiIndex.from_frame(sessions[["subject", "session"]].astype(str))
    return sessions.assign(phase=phase.reindex(key).to_numpy())


def assign_phase(sessions: pd.DataFrame, protocol: pd.DataFrame) -> pd.DataFrame:
    """``treatment`` from each subject's first treatment session on (by session number), else ``baseline``."""
    switch = sessions["subject"].astype(str).map(protocol.set_index("subject")["switch_session"])
    number = pd.to_numeric(sessions["session"], errors="coerce")
    return sessions.assign(phase=np.where(switch.notna() & (number >= switch), "treatment", "baseline"))


def add_eeg(study: Study, files: Sequence[Path], options: EEGOptions) -> tuple[Study, pd.DataFrame]:
    """EEG features for every OpenBCI file that matches a session start; the match table lists every file."""
    from .. import eeg
    montage = eeg.get_montage(options.montage)
    if options.channels:
        montage = montage.subset(list(options.channels))
    starts = (study.sessions[["subject", "session", "task", "start"]].dropna(subset=["start"])
              .sort_values("start"))
    recs, rows = [], []
    for f in files:
        rec = eeg.read_openbci(f, montage=montage, subject=Path(f).parent.parent.name)
        hit = pd.merge_asof(pd.DataFrame({"start": [rec.start]}), starts[starts["subject"] == rec.subject],
                            on="start", direction="nearest", tolerance=pd.Timedelta(options.tolerance))
        session, task = hit.loc[0, "session"], hit.loc[0, "task"]
        rows.append({"file": str(f), "subject": rec.subject, "start": rec.start, "session": session, "task": task})
        if pd.notna(session):
            recs.append(rec.replace(session=str(session), task=str(task)))
    if recs:
        study = eeg.eeg_study(recs, measures=(), per_channel=False, study=study)
    return study, pd.DataFrame(rows)


# ---- wristband mapping and stream reading -------------------------------------------------------------------

def header(path: Path) -> tuple[str, ...]:
    return tuple(map(str, pd.read_csv(path, nrows=0).columns))


def wristband_groups(files: Sequence[Path]) -> dict[str, list[Path]]:
    """Files grouped by their header (one group per kind of export), keyed by the comma-joined header."""
    groups: dict[str, list[Path]] = {}
    for f in files:
        groups.setdefault(", ".join(header(f)), []).append(Path(f))
    return groups


def propose_mappings(inputs: Inputs, preset: str) -> dict[str, ColumnMapping]:
    """One proposed mapping per wristband file group, from its first file."""
    return {key: propose_mapping(files[0], preset) for key, files in wristband_groups(inputs.wristband).items()}


@dataclass
class StreamRead:
    """Streams read from files, a per-file log, and every warning or error, verbatim."""
    streams: pd.DataFrame
    log: pd.DataFrame
    messages: list[Message]


def read_streams(inputs: Inputs, mappings: Mapping[str, ColumnMapping], *, catalogue: Mapping[str, EMAItem] | None,
                 preset: str | None = None, subject: str | None = None) -> StreamRead:
    """Read every wristband file with its group's mapping and every EMA file with the item catalogue.

    A file that fails is logged with its error and the rest are still read,
    so one malformed export does not hide the others.
    """
    from ..io import read_ema, read_wristband
    frames, rows, messages = [], [], []

    def one(kind: str, f: Path, out: Outcome) -> None:
        name = Path(f).name
        messages.extend(m if name in m.text else Message(m.level, m.category, f"{name}: {m.text}", m.kind)
                        for m in out.all_messages())
        n = 0 if out.value is None else len(out.value)
        rows.append({"kind": kind, "file": inputs.relative(f), "rows": n,
                     "measures": ", ".join(sorted(out.value["measure"].unique())) if n else "",
                     "status": "ok" if out.ok else out.error.text})
        if n:
            frames.append(out.value)

    for key, files in wristband_groups(inputs.wristband).items():
        for f in files:
            one("wristband", f, capture(read_wristband, f, preset or inputs.preset, mapping=mappings.get(key),
                                        subject=subject or None))
    for f in inputs.ema:
        one("ema", f, capture(read_ema, f, catalogue=catalogue, subject=subject or None))
    streams = pd.concat(frames, ignore_index=True) if frames else empty(STREAM_COLUMNS)
    return StreamRead(streams, pd.DataFrame(rows, columns=["kind", "file", "rows", "measures", "status"]), messages)


__all__ = ["DEMO_ITEMS", "DEMO_PRESET", "DemoOptions", "EEGOptions", "Inputs", "StreamRead", "UPLOAD_KINDS",
           "add_eeg", "assign_phase", "build_base", "demo_config", "demo_exports", "discover", "header",
           "propose_mappings", "read_streams", "save_uploads", "simulate_demo", "wristband_groups"]
