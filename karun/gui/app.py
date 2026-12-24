"""The karun browser app: run with ``karun gui`` or ``python -m karun.gui``.

Six stages in a left rail, each with its status. The logic each stage calls
lives in the sibling modules; this file only lays out widgets and puts the
package's warnings and refusals on screen in its own words.
"""
from __future__ import annotations

import dataclasses
import re
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

import karun as kr
from karun.align import RULES, rule_table
from karun.design import DESIGNS, designs_table
from karun.gui import analyses as A
from karun.gui import editing as E
from karun.gui import figures as F
from karun.gui import report as R
from karun.gui import sources as S
from karun.gui.session import STAGES, Message, Outcome, Session, capture
from karun.io.ema import DIRECTIONS
from karun.io.wristband import MEASURES, available_presets, preset_table, save_preset
from karun.io.wristband.mapping import ROLES

SYMBOL = {"done": "✓", "ready": "○", "optional": "–", "locked": "◌", "attention": "!"}
LABEL = dict(STAGES)
ORDER = [s for s, _ in STAGES]


# ---- state and helpers --------------------------------------------------------------------------------------


def fit_height(n_rows: int, cap: int = 900) -> int:
    """Table height showing every row (up to ``cap`` pixels), so short tables never hide their last rows."""
    return min(cap, 38 + 35 * max(n_rows, 1))

def session() -> Session:
    if "pw" not in st.session_state:
        st.session_state.pw = Session()
    return st.session_state.pw


def workdir() -> Path:
    """A private temporary folder for this browser session (uploads, demo exports)."""
    if "workdir" not in st.session_state:
        st.session_state.workdir = tempfile.mkdtemp(prefix="karun-gui-")
    return Path(st.session_state.workdir)


_MD = re.compile(r"([\\`*_{}\[\]<>()#+\-.!|$~])")


def md(text: str) -> str:
    """``text`` escaped so that streamlit's markdown shows it exactly as the package wrote it."""
    return _MD.sub(r"\\\1", str(text))


def show(messages: list[Message], *, inline: int = 4) -> None:
    """Every warning and error, verbatim: refusals are results, not noise.

    Errors are always shown in place; beyond ``inline`` warnings, the rest are
    listed in an expander so that a long run of reader warnings does not push
    the stage off the screen.
    """
    errors = [m for m in messages if m.level == "error"]
    others = [m for m in messages if m.level != "error"]
    for m in errors + others[:inline]:
        _show(m)
    if len(others) > inline:
        with st.expander(f"{len(others) - inline} more warnings"):
            for m in others[inline:]:
                _show(m)


def _show(m: Message) -> None:
    if m.level == "error":
        st.error(f"**{md(m.head)}**: {md(m.text)}")
    elif m.level == "warning":
        st.warning(f"**{md(m.category)}**: {md(m.text)}")
    else:
        st.info(md(m.text))


def goto(stage: str) -> None:
    st.session_state.stage = stage


def next_button(stage: str) -> None:
    i = ORDER.index(stage)
    if i + 1 < len(ORDER):
        nxt = ORDER[i + 1]
        st.button(f"Next: {LABEL[nxt]}", key=f"next_{stage}", on_click=goto, args=(nxt,), type="primary")


@st.cache_data(show_spinner=False, max_entries=4)
def cached_demo(n_subjects: int, n_sessions: int, staggered: bool, seed: int) -> kr.Study:
    return S.simulate_demo(S.DemoOptions(n_subjects, n_sessions, staggered, seed))


@st.cache_data(show_spinner=False, max_entries=4)
def cached_base(_inputs: S.Inputs, key: str, montage: str, channels: tuple[str, ...]) -> Outcome:
    """Sessions plus fNIRS and EEG processing for a set of files (``key`` identifies them and their dates)."""
    return capture(S.build_base, _inputs, S.EEGOptions(montage, channels))


def inputs_key(inputs: S.Inputs) -> str:
    files = [inputs.participants, inputs.sessions, inputs.protocol, *inputs.fnirs, *inputs.eeg]
    return "|".join(f"{f}:{Path(f).stat().st_mtime_ns}" for f in files if f is not None)


@st.cache_data(show_spinner=False, max_entries=32)
def cached_run(_study: kr.Study, version: int, key: str, params: dict, design: str) -> A.Result:
    return A.run(_study, key, params, design=design)


def import_files(base: kr.Study, inputs: S.Inputs, *, source: str, catalogue: dict, preset: str,
                 messages: list[Message] = (), tables: dict | None = None, subject: str | None = None) -> None:
    """Read the streams with proposed mappings and hand the study to the session."""
    sess = session()
    mappings = S.propose_mappings(inputs, preset) if inputs.wristband else {}
    read = S.read_streams(inputs, mappings, catalogue=catalogue, preset=preset, subject=subject)
    if len(read.streams):
        base.add_streams(read.streams)
    tables = dict(tables or {})
    if len(read.log):
        tables["files read"] = read.log
    sess.set_import(base, source=source, messages=[*messages, *read.messages], tables=tables, inputs=inputs,
                    catalogue=catalogue, mappings=mappings, preset=preset)
    st.session_state.subject_override = subject


# ---- stages -------------------------------------------------------------------------------------------------

def stage_import(sess: Session) -> None:
    st.header("1. Import")
    st.write("Start from the built-in simulator, which plants known effects in a full multimodal study, "
             "or from your own exports.")
    mode = st.radio("Source", ["Simulator demo", "Folder", "Upload files"], key="import_mode", horizontal=True)
    if mode == "Simulator demo":
        c = st.columns(4)
        n_sub = c[0].number_input("Subjects", 2, 40, 8, key="demo_subjects")
        n_ses = c[1].number_input("Sessions per subject", 4, 40, 12, key="demo_sessions")
        design = c[2].radio("Treatment start", ["staggered", "blocked"], key="demo_design",
                            help="Staggered: subjects switch to treatment at different sessions (a multiple "
                                 "baseline). Blocked: everyone switches halfway, so treatment is confounded "
                                 "with time.")
        seed = c[3].number_input("Seed", 0, 10_000, 7, key="demo_seed")
        exports = st.checkbox("Write wristband and EMA as device exports and read them back (exercises the "
                              "column mapper)", key="demo_exports")
        if st.button("Load demo", key="load_demo", type="primary"):
            opts = S.DemoOptions(int(n_sub), int(n_ses), design == "staggered", int(seed), exports)
            label = f"simulator demo: {opts.n_subjects} x {opts.n_sessions}, {design}, seed {opts.seed}"
            with st.spinner("Simulating the study..."):
                if exports:
                    base, inputs = S.demo_exports(opts, Path(tempfile.mkdtemp(dir=workdir(), prefix="demo-")))
                    import_files(base, inputs, source=label + " (device exports)", catalogue=S.DEMO_ITEMS,
                                 preset=S.DEMO_PRESET)
                else:
                    sess.set_import(cached_demo(*dataclasses.astuple(opts)[:4]), source=label,
                                    catalogue=S.DEMO_ITEMS)
    elif mode == "Folder":
        folder_import()
    else:
        upload_import()

    if sess.base is None:
        return
    st.subheader("Imported")
    st.code(sess.base.summary(), language=None)
    show(sess.import_messages)
    for name, t in sess.import_tables.items():
        with st.expander(f"{name} ({len(t)} rows)"):
            st.dataframe(t, hide_index=True)
    with st.expander("Sessions"):
        st.dataframe(sess.base.sessions, hide_index=True)
    if len(sess.base.participants):
        with st.expander("Participants"):
            st.dataframe(sess.base.participants, hide_index=True)
    next_button("import")


def eeg_options(prefix: str) -> tuple[str, tuple[str, ...]]:
    c = st.columns(2)
    montage = c[0].selectbox("EEG montage", list(kr.eeg.MONTAGES), key=f"{prefix}_montage")
    channels = c[1].text_input("EEG electrodes in board order", ", ".join(S.EEGOptions().channels),
                               key=f"{prefix}_channels")
    return montage, tuple(ch.strip() for ch in channels.split(",") if ch.strip())


def folder_import() -> None:
    st.markdown("The folder layout is described in the docs: `participants.csv`, optional `sessions.csv` and "
                "`protocol.csv`, then per subject `wristband/`, `ema/`, fNIRS `*_SensorData_*.csv` and "
                "OpenBCI `OpenBCI-RAW-*.txt` files.")
    path = st.text_input("Study folder", key="folder_path")
    preset = st.selectbox("Wristband preset", list(available_presets()), key="folder_preset")
    montage, channels = eeg_options("folder")
    if not path:
        return
    out = capture(S.discover, path, preset=preset)
    if not out.ok:
        show([out.error])
        return
    inputs: S.Inputs = out.value
    st.dataframe(inputs.table(), hide_index=True)
    if inputs.fnirs:
        st.caption(f"{len(inputs.fnirs)} fNIRS recordings will be processed (about a second each).")
    if st.button("Import folder", key="import_folder", type="primary", disabled=inputs.empty):
        with st.spinner("Reading sessions and processing brain recordings..."):
            base = cached_base(inputs, inputs_key(inputs), montage, channels)
        if not base.ok:
            show(base.all_messages())
            return
        study, tables = base.value
        import_files(study, inputs, source=f"folder {Path(path).name}", catalogue=dict(kr.io.item_catalogue()),
                     preset=preset, messages=base.messages, tables=tables)


def upload_import() -> None:
    st.markdown("Upload wristband CSVs, EMA exports, `participants.csv` (subject, group) and `sessions.csv` "
                "(subject, session, start, end[, task, phase]). The subject of a wristband or EMA file is read "
                "from its name (e.g. `1001_heart_rate.csv`), a subject column, or the box below.")
    files = {kind: st.file_uploader(kind, type=["csv"], accept_multiple_files=kind in ("wristband", "ema"),
                                    key=f"upload_{kind}") for kind in S.UPLOAD_KINDS}
    subject = st.text_input("Subject id for these files (blank: from file names)", key="upload_subject")
    preset = st.selectbox("Wristband preset", list(available_presets()), key="upload_preset")
    if st.button("Import uploads", key="import_uploads", type="primary"):
        chosen = {k: [(f.name, f.getvalue()) for f in (v if isinstance(v, list) else [v]) if f is not None]
                  for k, v in files.items()}
        inputs = S.save_uploads(Path(tempfile.mkdtemp(dir=workdir(), prefix="upload-")), chosen)
        base = capture(S.build_base, inputs)
        if not base.ok:
            show(base.all_messages())
            return
        study, tables = base.value
        import_files(study, inputs, source="uploaded files", catalogue=dict(kr.io.item_catalogue()), preset=preset,
                     messages=base.messages, tables=tables, subject=subject or None)


def stage_map(sess: Session) -> None:
    st.header("2. Map columns")
    inputs: S.Inputs | None = sess.inputs if isinstance(sess.inputs, S.Inputs) else None
    if inputs is None or not inputs.wristband:
        st.info("There are no wristband exports to map: the streams are already in canonical form. "
                "To try the column mapper on vendor files, load the demo with 'device exports'.")
    else:
        mapping_editor(sess, inputs)
    edited_items = catalogue_editor(sess)
    if inputs is not None and (inputs.wristband or inputs.ema):
        if st.button("Apply mapping and item declarations", key="apply_mapping", type="primary"):
            apply_mapping(sess, inputs, edited_items)
    elif edited_items is not None and st.button("Apply item declarations", key="apply_items", type="primary"):
        out = capture(E.catalogue_from_frame, edited_items, sess.catalogue or None)
        if out.ok:
            sess.set_catalogue(out.value)
            st.success("Item declarations applied; run the alignment again.")
        show(out.all_messages())
    show(sess.mapping_messages)
    next_button("map")


def mapping_editor(sess: Session, inputs: S.Inputs) -> None:
    presets = available_presets()
    names = list(presets)
    preset = st.selectbox("Brand preset", names, index=names.index(sess.preset) if sess.preset in names else 0,
                          key="map_preset")
    p = presets[preset]
    st.caption(f"{p.name} ({p.layout} layout). {p.notes} "
               + ("Verified against a real export." if p.verified else
                  "Not verified against a real export of this device: check every row."))
    if preset != sess.preset and st.button("Propose mappings with this preset", key="repropose"):
        sess.mappings, sess.preset = S.propose_mappings(inputs, preset), preset
        sess.mapping_confirmed = False
    with st.expander("All presets"):
        st.dataframe(preset_table(), hide_index=True)
    groups = S.wristband_groups(inputs.wristband)
    st.session_state.mapping_edits = {}
    measures = sorted(MEASURES)
    for i, (key, files) in enumerate(groups.items()):
        m = sess.mappings.get(key)
        if m is None:
            continue
        frame = E.mapping_frame(m)
        st.markdown(f"**{len(files)} file(s) like `{inputs.relative(files[0])}`**")
        st.caption(f"columns: {key}")
        opts = [""] + sorted(set(measures) | set(frame["measure"]) - {""})
        st.session_state.mapping_edits[key] = st.data_editor(
            frame, key=f"mapping_{i}", hide_index=True, disabled=["kind", "source", "confidence"],
            column_config={"role": st.column_config.SelectboxColumn(options=list(ROLES), required=True),
                           "measure": st.column_config.SelectboxColumn(options=opts),
                           "scale": st.column_config.NumberColumn(format="%.6g")})
    with st.expander("Save the corrected mapping as a user preset"):
        c = st.columns([2, 2, 1])
        pid = c[0].text_input("Preset id", key="preset_id")
        pname = c[1].text_input("Name", key="preset_name")
        verified = c[2].checkbox("verified", key="preset_verified",
                                 help="Tick only when the mapping was checked against a real export of the device.")
        if st.button("Save preset", key="save_preset", disabled=not pid):
            edited = edited_mappings(sess)
            if edited.ok:
                out = capture(lambda: save_preset(E.combined_preset(edited.value, pid, pname or None,
                                                                    verified=verified)))
                if out.ok:
                    st.success(f"Saved {out.value.name}; it now appears in the preset list.")
                show(out.all_messages())
            else:
                show(edited.all_messages())


def edited_mappings(sess: Session) -> Outcome:
    def build():
        return {key: E.apply_mapping_edits(sess.mappings[key], df)
                for key, df in st.session_state.get("mapping_edits", {}).items()}
    return capture(build)


def catalogue_editor(sess: Session) -> pd.DataFrame | None:
    base = sess.base
    items = sorted(base.streams.loc[base.streams["modality"] == "ema", "measure"].unique()) if len(base.streams) else []
    if isinstance(sess.inputs, S.Inputs) and sess.inputs.ema and not items:
        st.warning("EMA files were found but no items were read from them; see the import messages.")
    if not items:
        return None
    st.subheader("EMA items")
    st.caption("Direction decides how items combine (opposite directions cancel); the scale bounds valid "
               "answers and identifies missing-data codes; the rule is the item's default alignment.")
    return st.data_editor(
        E.catalogue_frame(sess.catalogue or kr.io.item_catalogue(), items), key="ema_items", hide_index=True,
        disabled=["item"],
        column_config={"direction": st.column_config.SelectboxColumn(options=list(DIRECTIONS), required=True),
                       "default_rule": st.column_config.SelectboxColumn(options=list(RULES), required=True)})


def apply_mapping(sess: Session, inputs: S.Inputs, edited_items: pd.DataFrame | None) -> None:
    mappings = edited_mappings(sess)
    if not mappings.ok:
        show(mappings.all_messages())
        return
    catalogue = sess.catalogue
    if edited_items is not None:
        cat = capture(E.catalogue_from_frame, edited_items, sess.catalogue or None)
        if not cat.ok:
            show(cat.all_messages())
            return
        catalogue = cat.value
    with st.spinner("Reading the exports with the corrected mapping..."):
        read = S.read_streams(inputs, mappings.value or sess.mappings, catalogue=catalogue, preset=sess.preset,
                              subject=st.session_state.get("subject_override"))
    sess.catalogue = dict(catalogue)
    sess.replace_streams(read.streams, read.messages, mappings=mappings.value or sess.mappings)
    sess.import_tables["files read"] = read.log
    st.success(f"Read {len(read.streams):,} readings of {read.streams['measure'].nunique() if len(read.streams) else 0}"
               " measures. Run the alignment again.")
    with st.expander("Files read"):
        st.dataframe(read.log, hide_index=True)


def stage_align(sess: Session) -> None:
    st.header("3. Align")
    if not sess.has_streams:
        st.info("The study has no streams: its features are already one value per session.")
        next_button("align")
        return
    st.write("Each stream measure becomes one value per session by its own rule. The defaults come from the "
             "measure catalogue and the EMA item declarations; change any of them here.")
    frame = E.rule_frame(sess.base, sess.catalogue, sess.rules)
    edited = st.data_editor(frame, key="rules", hide_index=True, height=fit_height(len(frame)),
                            disabled=["modality", "measure", "readings", "default_rule"],
                            column_config={"rule": st.column_config.SelectboxColumn(options=list(RULES),
                                                                                    required=True)})
    with st.expander("Rule catalogue"):
        st.dataframe(rule_table(), hide_index=True)
    if st.button("Run alignment", key="run_align", type="primary"):
        rules = capture(E.rules_from_frame, edited)
        if not rules.ok:
            show([rules.error])
        else:
            with st.spinner("Aligning streams to sessions..."):
                sess.run_alignment(rules.value)
    if sess.alignment is None:
        show(sess.align_messages)
        return
    a = sess.alignment
    cov = a.coverage
    c = st.columns(3)
    c[0].metric("features aligned", a.features["measure"].nunique())
    c[1].metric("session x feature cells with a value", f"{(cov['reason'] == 'ok').mean():.0%}")
    c[2].metric("alignment warnings", sum(m.level == "warning" for m in sess.align_messages))
    show(sess.align_messages)
    st.subheader("Coverage")
    st.dataframe(a.summary(), hide_index=True)
    if "coverage" not in sess.figures and len(cov):
        sess.figures["coverage"] = F.to_png(F.coverage_figure(cov))
    if "coverage" in sess.figures:
        st.image(sess.figures["coverage"])
    st.subheader("Why values are missing")
    st.dataframe(R.missing_reasons(cov), hide_index=True)
    with st.expander(f"Full coverage report ({len(cov)} rows)"):
        st.dataframe(cov, hide_index=True)
    next_button("align")


def stage_design(sess: Session) -> None:
    st.header("4. Design")
    d = sess.design()
    if d.ok:
        inf = d.value
        st.success(f"**{md(inf.design.name)}** ({md(inf.id)}), {'declared' if inf.declared else 'inferred'}: "
                   f"{md(inf.reason)}")
        st.caption(inf.design.description)
        for n in inf.notes:
            st.info(md(n))
    else:
        show([d.error])
    options = ["(infer from the data)", *DESIGNS]
    current = options.index(sess.declared_design) if sess.declared_design in options else 0
    c = st.columns([3, 1])
    choice = c[0].selectbox("Declare a design", options, index=current, key="declare_design",
                            help="A declared design is honoured only when the data meet its minimums.")
    if c[1].button("Apply", key="apply_design"):
        out = sess.declare_design(None if choice == options[0] else choice)
        if out.ok:
            st.rerun()
        show([out.error])
    with st.expander("Design catalogue"):
        st.dataframe(designs_table(), hide_index=True)
    if not d.ok:
        return
    avail = sess.available()
    st.subheader(f"Available analyses: {int(avail['ok'].sum())} of {len(avail)}")
    view = avail.assign(status=avail["ok"].map({True: "available", False: "refused"}))[
        ["analysis", "status", "reason", "description"]]
    st.dataframe(view.style.apply(lambda r: [("color: #c62f2d" if r["status"] == "refused" else "")] * len(r),
                                  axis=1), hide_index=True, height=fit_height(len(view)))
    if "phase" in sess.study.sessions and sess.study.sessions["phase"].nunique() >= 2:
        st.subheader("Treatment and time")
        diag = capture(kr.intervention.design_diagnostic, sess.study)
        if diag.ok:
            (st.warning if diag.value.confounded else st.info)(md(diag.value.message))
        show(diag.all_messages())
    next_button("design")


def stage_analyses(sess: Session) -> None:
    st.header("5. Analyses")
    study = sess.study
    keys = list(A.SPECS)
    key = st.selectbox("Analysis", keys, key="analysis", format_func=lambda k: f"{A.SPECS[k].group}: "
                                                                               f"{A.SPECS[k].title}")
    spec = A.SPECS[key]
    st.caption(spec.description)
    checks = A.gate(study, key)
    for i, ch in enumerate(checks):
        text = f"**{md(ch.analysis)}**: {md(ch.reason)}"
        if ch.ok:
            st.success(text)
        elif i == 0:
            st.error(f"**refused**: {text}")
        else:
            st.warning(f"**withheld**: {text}")
    if any(ch.ok for ch in checks):
        st.caption("A green check means the design and the data allow the analysis, not that it is well powered "
                   "or calibrated at this number of people and sessions.")
    if not checks:
        st.caption("This analysis checks its own preconditions (phases, staggering, lagged pairs) and says "
                   "when they are not met.")
    params = analysis_params(study, key)
    if params is None:
        return
    if st.button("Run", key="run_analysis", type="primary"):
        design = sess.design()
        with st.spinner(f"Running {spec.title.lower()}..."):
            res = cached_run(study, sess.version, key, params, design.value.id if design.ok else "")
        sess.add_result(dataclasses.replace(res, id=len(sess.results) + 1))
    for i, r in enumerate(reversed(sess.results)):
        with st.expander(r.heading(), expanded=i == 0):
            render_result(r)
    if sess.results:
        next_button("analyses")


def analysis_params(study: kr.Study, key: str) -> dict | None:
    """The inputs analysis ``key`` needs, as widgets; None when the study has nothing to offer it."""
    needs = A.SPECS[key].needs
    p: dict = {}
    feats = A.feature_choices(study)
    if needs == "map":
        maps = A.map_choices(study)
        if not maps:
            st.info("The study has no maps (per-session channel or connectivity patterns).")
            return None
        p["map"] = st.selectbox("Map", maps, index=A.pick(maps, "fnirs / NBack / hbo_beta/task", "fnirs"),
                                key=f"{key}_map")
    elif needs == "feature":
        if not feats:
            st.info("The study has no session features yet.")
            return None
        p["feature"] = st.selectbox("Feature", feats, index=A.pick(feats, "/dlPFC", "fnirs"), key=f"{key}_feature")
    elif needs == "pair":
        if len(feats) < 2:
            st.info("Coupling needs two session features.")
            return None
        c = st.columns(2)
        if key == "coupling":
            p["y"] = c[0].selectbox("Outcome y", feats, index=A.pick(feats, "/dlPFC", "fnirs"), key=f"{key}_y")
            p["x"] = c[1].selectbox("Predictor x", feats, index=A.pick(feats, "ema:happy", "ema:", exclude=(p["y"],)),
                                    key=f"{key}_x")
        else:
            p["x"] = c[0].selectbox("Leading x", feats, index=A.pick(feats, "ema:happy", "ema:"), key=f"{key}_x")
            p["y"] = c[1].selectbox("Following y", feats, index=A.pick(feats, "/dlPFC", "fnirs"), key=f"{key}_y")
    elif needs == "features":
        if not feats:
            st.info("The study has no session features yet.")
            return None
        default = [f for f in feats if f.rsplit("/", 1)[-1] in ("dlPFC", "vlPFC", "OFC", "FP")] or feats[:1]
        p["measures"] = st.multiselect("Features", feats, default=default, key=f"{key}_measures")
    elif needs == "variables":
        streams = A.stream_choices(study)
        sources = (["daily streams"] if streams else []) + ["session features"]
        p["source"] = st.radio("Series", sources, key=f"{key}_source", horizontal=True)
        pool = streams if p["source"] == "daily streams" else feats
        default = [v for v in pool if v.startswith("ema:")][:2] or pool[:2]
        p["variables"] = st.multiselect("Variables (2 to 4)", pool, default=default, max_selections=4,
                                        key=f"{key}_variables")
    c = st.columns(4)
    if key == "reliability":
        p["n_iter"] = c[0].number_input("Split-half iterations", 20, 5000, 200, key=f"{key}_n")
    if key in ("fingerprint", "change"):
        p["n_perm"] = c[0].number_input("Permutations", 50, 10_000, 500, key=f"{key}_n")
    if key in ("change", "growth", "lagged"):
        p["time"] = c[1].selectbox("Time axis", ["order", "start"], key=f"{key}_time")
    if key == "growth":
        p["shape"] = c[2].selectbox("Shape", ["linear", "quadratic"], key=f"{key}_shape")
    if key == "coupling":
        p["adjust_order"] = c[0].checkbox("Adjust for session order", key=f"{key}_order")
    if key == "lagged":
        p["max_lag"] = c[0].number_input("Max lag", 1, 10, 2, key=f"{key}_lag")
    if key == "intervention":
        p["n_boot"] = c[0].number_input("Bootstrap draws", 50, 10_000, 500, key=f"{key}_boot")
        p["n_perm"] = c[1].number_input("Permutations", 50, 10_000, 500, key=f"{key}_perm")
    if key == "var":
        p["lag"] = c[0].number_input("Lag order p", 1, 3, 1, key=f"{key}_p")
        p["standardise"] = c[1].checkbox("Standardise within person", True, key=f"{key}_std")
        p["detrend"] = c[2].checkbox("Detrend", False, key=f"{key}_detrend")
        p["min_pairs"] = c[3].number_input("Min lagged pairs", 3, 200, 10, key=f"{key}_pairs")
    if key in ("reliability", "fingerprint", "change", "intervention"):
        p["seed"] = c[3].number_input("Seed", 0, 10_000, 0, key=f"{key}_seed")
    return p


def render_result(r: A.Result) -> None:
    if r.design:
        st.caption(f"design: {r.design}")
    for s in r.summary:
        st.markdown(md(s))
    show(r.messages + ([r.error] if r.error else []))
    for png in r.figures:
        st.image(png)
    if r.tables:
        tabs = st.tabs(list(r.tables))
        for tab, (name, t) in zip(tabs, r.tables.items()):
            with tab:
                st.dataframe(t, hide_index=True)


def stage_report(sess: Session) -> None:
    st.header("6. Report")
    n_ok = sum(r.ok for r in sess.results)
    st.write(f"The report holds the import, the mapping, the alignment coverage, the design check and every "
             f"analysis run in this session: {n_ok} completed and {len(sess.results) - n_ok} refused or failed, "
             "each with the package's warnings.")
    if st.button("Build report", key="build_report", type="primary"):
        with st.spinner("Building the report..."):
            st.session_state.report = (R.build_html(sess, coverage_png=sess.figures.get("coverage")),
                                       R.build_zip(sess))
        sess.report_built = True
    if "report" not in st.session_state:
        return
    if not sess.report_built:
        st.warning("The session changed since the report was built; build it again to include the changes.")
    html, archive = st.session_state.report
    c = st.columns(2)
    c[0].download_button("Download HTML report", html, file_name="karun_report.html", mime="text/html",
                         key="download_html")
    c[1].download_button("Download tables (ZIP of CSVs)", archive, file_name="karun_tables.zip",
                         mime="application/zip", key="download_zip")
    st.caption(f"HTML report: {len(html) / 1e6:.1f} MB; ZIP: {len(archive) / 1e3:.0f} kB.")


RENDER = {"import": stage_import, "map": stage_map, "align": stage_align, "design": stage_design,
          "analyses": stage_analyses, "report": stage_report}


def stage_id(value: object) -> str:
    """The stage id for a rail selection. The rail's labels carry a status note that changes as the session
    advances, and the browser can send back the label it last showed instead of the stage id; such a label is
    mapped to its stage, and anything else to the first stage."""
    if value in ORDER:
        return str(value)
    text = str(value)
    return next((s for s in ORDER if f"{ORDER.index(s) + 1}. {LABEL[s]}" in text), ORDER[0])


def current_stage() -> str:
    value = stage_id(st.session_state.get("stage", ORDER[0]))
    st.session_state.stage = value
    return value


def main() -> None:
    st.set_page_config(page_title="karun", layout="wide")
    sess = session()
    stage = current_stage()
    status = sess.status(stage)
    if status.state == "locked":
        st.header(f"{ORDER.index(stage) + 1}. {LABEL[stage]}")
        st.info(f"This stage is locked: {status.note}.")
    else:
        RENDER[stage](sess)
    # the rail is drawn last so that its status marks include whatever this run just did
    with st.sidebar:
        st.title("karun")
        st.caption(f"version {kr.__version__}: dense-sampled multimodal wearable analysis")

        def label(s: str) -> str:
            status = sess.status(s)
            return f"{SYMBOL[status.state]}  {ORDER.index(s) + 1}. {LABEL[s]}: {status.note}"
        st.radio("Pipeline", ORDER, key="stage", format_func=label)
        st.caption("✓ done, ○ ready, – optional, ◌ locked, ! needs attention")


main()
