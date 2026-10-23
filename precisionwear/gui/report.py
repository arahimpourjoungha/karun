"""The session as a self-contained HTML report and a ZIP of CSV tables.

The report records the pipeline, not only its results: what was imported,
the column mappings and item declarations used, the alignment rules and
their coverage (with the reason every missing value is missing), the design
the study was analysed under and the full catalogue of what that design
does and does not support, then every analysis run, refusals included, each
with the package's own warnings beside it.
"""
from __future__ import annotations

import base64
import html
import io
import re
import zipfile
from datetime import datetime

import pandas as pd

from .. import __version__
from .session import Message, Session

MAX_ROWS = 300

CSS = """
:root { --ink:#0b0b0b; --ink2:#52514e; --muted:#8a8984; --grid:#e4e3df; --surface:#ffffff; --panel:#f6f5f2;
        --ok:#1baf7a; --warn:#b07a00; --warn-bg:#fdf6e3; --bad:#c62f2d; --bad-bg:#fdecea; }
@media (prefers-color-scheme: dark) {
  :root { --ink:#ecebe7; --ink2:#c2c0bb; --muted:#8a8984; --grid:#3a3936; --surface:#1b1b1a; --panel:#242422;
          --warn-bg:#3a3220; --bad-bg:#3d2322; }
}
* { box-sizing: border-box; }
body { margin:0; background:var(--surface); color:var(--ink);
       font:15px/1.5 -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
main { max-width: 1040px; margin: 0 auto; padding: 32px 16px 64px; }
h1 { font-size: 26px; margin: 0 0 4px; } h2 { font-size: 20px; margin: 40px 0 8px; border-bottom: 1px solid var(--grid);
padding-bottom: 4px; } h3 { font-size: 16px; margin: 24px 0 6px; }
.meta { color: var(--ink2); margin: 0 0 16px; }
.msg { border-left: 4px solid var(--warn); background: var(--warn-bg); padding: 6px 10px; margin: 6px 0;
       white-space: pre-wrap; }
.msg.error { border-color: var(--bad); background: var(--bad-bg); }
.msg b { font-weight: 600; }
.ok { color: var(--ok); font-weight: 600; } .refused { color: var(--bad); font-weight: 600; }
.scroll { overflow-x: auto; margin: 8px 0; }
table { border-collapse: collapse; font-size: 13px; font-variant-numeric: tabular-nums; }
th, td { border-bottom: 1px solid var(--grid); padding: 3px 8px; text-align: left; vertical-align: top; }
th { background: var(--panel); position: sticky; top: 0; }
img { max-width: 100%; height: auto; background: #fff; border-radius: 4px; }
pre { background: var(--panel); padding: 8px; overflow-x: auto; }
.note { color: var(--ink2); font-size: 13px; }
"""


def _e(text) -> str:
    return html.escape(str(text))


def table_html(df: pd.DataFrame) -> str:
    """A table, truncated to :data:`MAX_ROWS` rows with a note (the ZIP has every row)."""
    if df is None or df.empty:
        return '<p class="note">(empty table)</p>'
    shown = df.head(MAX_ROWS)
    body = shown.to_html(index=False, border=0, float_format=lambda v: f"{v:.4g}", na_rep="", escape=True)
    note = (f'<p class="note">First {MAX_ROWS} of {len(df)} rows; the CSV export has all of them.</p>'
            if len(df) > MAX_ROWS else "")
    return f'<div class="scroll">{body}</div>{note}'


def messages_html(messages: list[Message]) -> str:
    out = []
    for m in messages:
        cls = "msg error" if m.level == "error" else "msg"
        out.append(f'<div class="{cls}"><b>{_e(m.head)}</b> {_e(m.text)}</div>')
    return "".join(out)


def figure_html(png: bytes, alt: str) -> str:
    return f'<img alt="{_e(alt)}" src="data:image/png;base64,{base64.b64encode(png).decode()}">'


def build_html(session: Session, *, coverage_png: bytes | None = None, title: str = "precisionwear report") -> str:
    """The whole session as one HTML page (figures embedded, no external files)."""
    from .editing import rule_frame
    parts = [f"<h1>{_e(title)}</h1>",
             f'<p class="meta">precisionwear {_e(__version__)} · generated {datetime.now():%Y-%m-%d %H:%M} · '
             f"source: {_e(session.source or 'none')}</p>"]
    study = session.study if session.study is not None else session.base

    parts.append("<h2>1. Data</h2>")
    if study is None:
        parts.append('<p class="note">Nothing was imported.</p>')
    else:
        parts.append(f"<pre>{_e(study.summary())}</pre>")
        for name, t in session.import_tables.items():
            parts.append(f"<h3>{_e(name)}</h3>{table_html(t)}")
        parts.append(messages_html(session.import_messages))

    if session.mapping_confirmed or session.mapping_messages:
        parts.append("<h2>2. Column mapping and EMA items</h2>")
        for name, t in session_tables(session, "mapping").items():
            parts.append(f"<h3>{_e(name)}</h3>{table_html(t)}")
        parts.append(messages_html(session.mapping_messages))

    parts.append("<h2>3. Alignment</h2>")
    if session.alignment is None:
        parts.append('<p class="note">' + ("No streams to align." if not session.has_streams
                                           else "Alignment was not run.") + "</p>")
        parts.append(messages_html(session.align_messages))
    else:
        if session.base is not None:
            parts.append("<h3>Rules</h3>" + table_html(rule_frame(session.base, session.catalogue, session.rules)))
        parts.append("<h3>Coverage</h3>" + table_html(session.alignment.summary()))
        if coverage_png is not None:
            parts.append(figure_html(coverage_png, "alignment coverage by feature"))
        parts.append("<h3>Why values are missing</h3>" + table_html(missing_reasons(session.alignment.coverage)))
        parts.append(messages_html(session.align_messages))

    parts.append("<h2>4. Design</h2>")
    d = session.design() if study is not None else None
    if d is not None and d.ok:
        inf = d.value
        parts.append(f"<p><b>{_e(inf.design.name)}</b> (<code>{_e(inf.id)}</code>), "
                     f"{'declared' if inf.declared else 'inferred'}: {_e(inf.reason)}.</p>"
                     f'<p class="note">{_e(inf.design.description)}</p>')
        parts += [f'<div class="msg">{_e(n)}</div>' for n in inf.notes]
        avail = session.available()
        if len(avail):
            a = avail.assign(status=avail["ok"].map({True: "available", False: "refused"}))
            parts.append("<h3>Available analyses</h3>" + table_html(a[["analysis", "status", "reason"]]))
    elif d is not None:
        parts.append(messages_html([d.error]))

    parts.append("<h2>5. Analyses</h2>")
    if not session.results:
        parts.append('<p class="note">No analyses were run.</p>')
    for r in session.results:
        status = '<span class="ok">ran</span>' if r.ok else f'<span class="refused">{_e(r.error.kind)}</span>'
        parts.append(f"<h3>{_e(r.heading())} · {status}</h3>")
        if r.design:
            parts.append(f'<p class="note">design: {_e(r.design)}</p>')
        parts += [f"<p>{_e(s)}</p>" for s in r.summary]
        parts.append(messages_html(r.messages + ([r.error] if r.error else [])))
        parts += [figure_html(png, r.title) for png in r.figures]
        for name, t in r.tables.items():
            parts.append(f"<h4>{_e(name)}</h4>{table_html(t)}")

    return ("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
            f"<title>{_e(title)}</title><style>{CSS}</style></head><body><main>"
            + "\n".join(parts) + "</main></body></html>")


def missing_reasons(coverage: pd.DataFrame) -> pd.DataFrame:
    """Sessions without a value, counted by feature and reason."""
    miss = coverage[coverage["reason"] != "ok"]
    if miss.empty:
        return pd.DataFrame(columns=["modality", "feature", "reason", "sessions"])
    return (miss.groupby(["modality", "feature", "reason"]).size().rename("sessions").reset_index()
            .sort_values(["modality", "feature", "sessions"], ascending=[True, True, False]))


def session_tables(session: Session, part: str = "all") -> dict[str, pd.DataFrame]:
    """Named tables describing the pipeline (``part``: ``mapping``, ``pipeline`` or ``all``)."""
    from .editing import catalogue_frame, mapping_frame
    out: dict[str, pd.DataFrame] = {}
    if part in ("mapping", "all"):
        for key, m in session.mappings.items():
            out[f"wristband mapping: {key}"] = mapping_frame(m)
        if session.catalogue and session.base is not None and len(session.base.streams):
            items = sorted(session.base.streams.loc[session.base.streams["modality"] == "ema", "measure"].unique())
            if items:
                out["EMA items"] = catalogue_frame(session.catalogue, items)
    if part in ("pipeline", "all"):
        if session.study is not None:
            out["sessions"] = session.study.sessions
        for name, t in session.import_tables.items():
            out[name] = t
        if session.alignment is not None:
            out["alignment coverage summary"] = session.alignment.summary()
            out["alignment coverage"] = session.alignment.coverage
            out["alignment missing reasons"] = missing_reasons(session.alignment.coverage)
        if session.study is not None:
            avail = session.available()
            if len(avail):
                out["available analyses"] = avail
    return out


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_") or "table"


def build_zip(session: Session) -> bytes:
    """Every table of the session as CSV: pipeline tables first, then each analysis's, numbered by run."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, t in session_tables(session).items():
            z.writestr(f"pipeline/{_slug(name)}.csv", t.to_csv(index=False))
        if session.study is not None and len(session.study.features):
            z.writestr("pipeline/features.csv", session.study.features.to_csv(index=False))
        for r in session.results:
            stem = f"analyses/{r.id:02d}_{_slug(r.analysis)}"
            for name, t in r.tables.items():
                z.writestr(f"{stem}_{_slug(name)}.csv", t.to_csv(index=False))
            notes = [f"{r.heading()}", *r.summary, *(m.label() for m in r.messages),
                     *([r.error.label()] if r.error else [])]
            z.writestr(f"{stem}_messages.txt", "\n".join(notes) + "\n")
    return buf.getvalue()


__all__ = ["build_html", "build_zip", "missing_reasons", "session_tables", "table_html"]
