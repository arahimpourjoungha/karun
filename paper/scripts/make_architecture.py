"""Draw the architecture figure of the manuscript (paper/figures/architecture.pdf).

    python paper/scripts/make_architecture.py

A schematic only: boxes are the package's subpackages and data containers,
arrows the direction data flows. No numbers are drawn.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "figures"

INK = "#222222"
MUTED = "#666666"
C_RAW = "#e8eef7"      # inputs
C_IO = "#cfe0f5"       # readers / modality pipelines
C_CORE = "#fbe3c6"     # Study
C_GATE = "#f6d0cc"     # design gate
C_AN = "#d4ecdd"       # analyses
C_SIM = "#e6e0f2"      # simulator


def box(ax, x, y, w, h, title, body="", fc="#ffffff", title_size=8.6, body_size=6.9, mono=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.012",
                                fc=fc, ec=INK, lw=0.8))
    ax.text(x + w / 2, y + h - 0.016, title, ha="center", va="top", fontsize=title_size, weight="bold",
            color=INK, family="monospace" if mono else None)
    if body:
        ax.text(x + w / 2, y + h - 0.050, body, ha="center", va="top", fontsize=body_size, color=INK,
                linespacing=1.25)


def arrow(ax, p, q, color=INK, style="-|>", ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=9, lw=0.9, color=color,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}", shrinkA=1, shrinkB=1))


def main() -> None:
    fig = plt.figure(figsize=(7.2, 5.0))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # ---- row 1: raw inputs ------------------------------------------------------------------------
    raw = [("wristband export", "minute HR, steps,\nnightly sleep, HRV"),
           ("EMA export", "prompted items,\nmissed prompts"),
           ("fNIRS recordings", "tablet sensor CSV\n+ behaviour"),
           ("EEG recordings", "OpenBCI text /\ngeneric CSV"),
           ("protocol", "participants.csv,\nsession phases")]
    xs = [0.03, 0.225, 0.42, 0.615, 0.81]
    for (t, b), x in zip(raw, xs):
        box(ax, x, 0.855, 0.165, 0.115, t, b, fc=C_RAW, mono=False)

    # ---- row 2: readers and modality pipelines -----------------------------------------------------
    mods = [("io.wristband", "device presets,\neditable column map", 0.03),
            ("io.ema", "item direction,\ncompliance, composites", 0.225),
            ("fnirs  (wnirs)", "QC, TDDR, MBLL,\nAR-IRLS GLM, connectivity", 0.42),
            ("eeg", "filters, artefacts,\nspectra, connectivity", 0.615)]
    for t, b, x in mods:
        box(ax, x, 0.69, 0.165, 0.12, t, b, fc=C_IO)
    for x in xs[:4]:
        arrow(ax, (x + 0.0825, 0.855), (x + 0.0825, 0.812))

    # ---- align -------------------------------------------------------------------------------------
    box(ax, 0.03, 0.545, 0.36, 0.1, "align", "one rule per measure (previous night,\n"
        "daily sum, nearest prompt ...) + coverage", fc=C_IO)

    # ---- Study -------------------------------------------------------------------------------------
    sx, sy, sw, sh = 0.42, 0.455, 0.555, 0.19
    ax.add_patch(FancyBboxPatch((sx, sy), sw, sh, boxstyle="round,pad=0.006,rounding_size=0.012",
                                fc=C_CORE, ec=INK, lw=1.0))
    ax.text(sx + 0.012, sy + sh - 0.016, "Study", ha="left", va="top", fontsize=9.5, weight="bold",
            family="monospace", color=INK)
    rows = [("participants", "subject, arm"),
            ("streams", "subject, timestamp, modality, measure, value"),
            ("sessions", "subject, session, start, end, task, phase, order"),
            ("features", "subject, session, task, modality, measure, value"),
            ("maps", "(modality, task, measure) -> session maps")]
    for i, (k, v) in enumerate(rows):
        yy = sy + sh - 0.058 - i * 0.026
        ax.text(sx + 0.02, yy, k, fontsize=7.0, family="monospace", weight="bold", va="center", color=INK)
        ax.text(sx + 0.135, yy, v, fontsize=6.8, family="monospace", va="center", color=INK)

    # arrows into Study / align
    arrow(ax, (0.1125, 0.69), (0.1125, 0.645))          # wristband -> align
    arrow(ax, (0.3075, 0.69), (0.3075, 0.645))          # ema -> align
    arrow(ax, (0.39, 0.595), (0.42, 0.575))             # align -> Study (features)
    arrow(ax, (0.5025, 0.69), (0.5025, 0.645))          # fnirs -> Study
    arrow(ax, (0.6975, 0.69), (0.6975, 0.645))          # eeg -> Study
    arrow(ax, (0.8925, 0.855), (0.8925, 0.645))         # protocol -> Study
    arrow(ax, (0.42, 0.535), (0.36, 0.545), rad=-0.3, color=MUTED, ls="--")   # Study streams/sessions -> align

    # ---- design gate -------------------------------------------------------------------------------
    box(ax, 0.03, 0.365, 0.945, 0.06, "", "", fc=C_GATE)
    ax.text(0.045, 0.395, "design gate", ha="left", va="center", fontsize=8.6, weight="bold",
            family="monospace", color=INK)
    ax.text(0.585, 0.395, "infer design (session, precision, precisiongroup, group, case-control);\n"
            "allow, refuse with a reason, or skip ineligible people; study flow (CONSORT-style)",
            ha="center", va="center", fontsize=6.9, color=INK)
    arrow(ax, (0.6975, 0.455), (0.6975, 0.427))

    # ---- analyses ----------------------------------------------------------------------------------
    an = [("longitudinal", "G-theory Rc / R1F,\nreliability, fingerprint,\nIIV, change points,\ngrowth curves,\nCAR(1) residuals,\nlocation-scale"),
          ("coupling", "within / between,\nlagged coupling,\nphase moderation"),
          ("intervention", "phase effects, time\nconfound, stepped\nwedge, ITS, AUC/NNT,\nearly response,\nselection, multiverse"),
          ("dynamics", "person VAR,\nmultilevel VAR,\nsurrogate tests,\nlagged chains"),
          ("missing", "compliance,\nMCAR diagnostic,\ndelta-adjusted MI,\ntipping point"),
          ("ml", "daily panel,\nleak-free datasets,\nbaselines, ablation,\noracle ceiling")]
    gap = 0.0105
    w = (0.945 - 5 * gap) / 6
    for i, (t, b) in enumerate(an):
        x = 0.03 + i * (w + gap)
        box(ax, x, 0.15, w, 0.195, t, b, fc=C_AN, body_size=6.3)
        arrow(ax, (x + w / 2, 0.365), (x + w / 2, 0.347))

    # ---- simulator ---------------------------------------------------------------------------------
    box(ax, 0.03, 0.015, 0.69, 0.11, "simulate", "", fc=C_SIM)
    ax.text(0.375, 0.05, "latent daily states (person VAR(1)) -> wristband, EMA, behaviour, fNIRS / EEG maps;\n"
            "returns Study + GroundTruth; writes the same study as raw device files for an end-to-end rebuild",
            ha="center", va="center", fontsize=6.4, color=INK, linespacing=1.3)
    box(ax, 0.735, 0.015, 0.24, 0.11, "planning", "scenario x design grid\n-> power, FPR, bias,\ncoverage, refusals",
        fc=C_SIM, body_size=6.3)
    arrow(ax, (0.72, 0.07), (0.735, 0.07), color=MUTED)
    arrow(ax, (0.985, 0.08), (0.985, 0.92), color=MUTED, ls="--", rad=0.0)

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "architecture.pdf")
    fig.savefig(OUT / "architecture.png", dpi=200)


if __name__ == "__main__":
    main()
