# The precisionwear GUI

A browser front end to the package, for working through a study without
writing code. It is an optional extra: the analysis code is the same, and
every table and figure the GUI shows comes from the same functions the Python
API exposes.

## Install and launch

```bash
pip install "precisionwear[gui]"      # adds streamlit
precisionwear gui                     # opens the app in a browser
python -m precisionwear.gui           # the same, without the console script
precisionwear gui --port 8600 --headless   # serve on another port without opening a browser
```

Any further options are passed to `streamlit run` (for example
`--theme.base dark`). `precisionwear --version` prints the version.

`import precisionwear` never imports streamlit. The GUI's logic lives in
modules that do not use it either (`precisionwear.gui.session`, `sources`,
`editing`, `analyses`, `figures`, `report`), so it can be tested and reused
without a browser. Only `precisionwear/gui/app.py` lays out widgets.

## The pipeline

The left rail lists six stages. Each shows its status: `✓` done, `○` ready,
`–` optional (nothing to do for this study), `◌` locked until an earlier
stage is done, `!` needs attention (a refusal or a failure). Changing an early
stage clears what was built on it: a new import drops the alignment and the
results; re-reading the streams or re-running the alignment drops the
results computed on the old features.

### 1. Import

* **Simulator demo.** A full multimodal study (wristband, EMA, fNIRS, EEG,
  behaviour) with every effect planted. Choose the number of subjects and
  sessions, the seed, and whether treatment starts are *staggered* (a
  multiple-baseline design, which can separate treatment from time) or
  *blocked* (everyone switches halfway, so treatment and time are
  confounded). With *device exports* ticked, the wristband and EMA streams
  are written as vendor files and read back, so the mapping stage has real
  headers to correct.
* **Folder.** Point the app at a study folder:

  ```
  participants.csv                  subject, group
  sessions.csv                      subject, session, start, end[, task, phase]   (optional)
  protocol.csv                      subject, switch_session                       (optional)
  <subject>/wristband/*.csv         wristband exports
  <subject>/ema/*.csv               EMA export (generic or REDCap-style)
  <subject>/**/*_SensorData_*.csv   fNIRS headband recordings
  <subject>/**/OpenBCI-RAW-*.txt    OpenBCI EEG recordings
  ```

  Sessions come from the fNIRS recordings (each carries subject, session,
  task and clock time) or, without them, from `sessions.csv`. EEG files join
  the session whose task started within a minute of the recording; give the
  electrode labels in board order. `protocol.csv` sets each session's phase
  (baseline before a subject's first treatment session, treatment from it).
  fNIRS processing takes about a second per recording and is cached.
* **Upload files.** Wristband and EMA CSVs, `participants.csv` and
  `sessions.csv`. A file's subject comes from its name
  (`1001_heart_rate.csv`), a subject column, or the subject typed in.

The stage shows what was read, every reader warning (for example missing-data
codes such as `99` that were removed), the sessions and the participants.

### 2. Map columns

Wristband files are grouped by header, because an export is usually one file
per measure. Each group gets the mapping `io.wristband.propose_mapping`
proposes for the chosen brand preset, as an editable table: the role of each
column (`time`, `subject`, `measure`, `ignore`, ...), the canonical measure
and the unit scale, with how confident the guess was. None of the built-in
presets has been verified against a real export of its device, and the stage
says so. A corrected mapping can be saved as a user preset (tick *verified*
only after checking it against a real export); it then appears in the preset
list.

The EMA item table declares each item's direction (higher better or worse,
quantity, binary, category), its response scale and its default alignment
rule. Directions decide how items combine; the scale decides which answers
are valid and which numbers are missing-data codes. *Apply* re-reads the
files with the corrected mapping and declarations.

### 3. Align

One row per stream measure with its default rule pre-filled (from the
measure catalogue and the item declarations); change any of them from the
rule catalogue (pre-session window, during, post-session, same-day mean,
daily sum, previous day, previous night, nearest prompt, last value, rolling
mean). *Run alignment* calls `align.align` and shows:

* every `AlignmentWarning`, verbatim (a nightly HRV summary under an
  hour-scale pre-session window, a count measure given an averaging rule, a
  feature that got no value at all);
* the coverage summary per feature and a chart of the share of sessions with a
  value, coloured by the reason for each missing one;
* the count of missing values by reason (`no readings in window`,
  `no readings for subject`, `no start time`, ...), and the full per-session
  coverage report.

### 4. Design

The design inferred from the data (or declared), with the reason, and the
design gate's whole catalogue: every analysis, available or refused, with the
reason either way. A design can be declared; the declaration is honoured only
when the data meet its minimums, and refused with the package's reason
otherwise. When sessions carry two phases, the treatment-time diagnostic
says whether treatment is confounded with time.

### 5. Analyses

Choose an analysis; the design gate's verdict is shown before it runs
(refused in red, partly withheld in amber). Each run calls the package
function and shows its summary, warnings, figure and tables:

| analysis | package call | input |
|---|---|---|
| Reliability curve | `longitudinal.reliability_curve` | a map |
| Fingerprint | `longitudinal.fingerprint` | a map |
| G-theory: R_c vs R_1F | `longitudinal.gtheory` | a map |
| Change detection | `longitudinal.change_detection` | a feature |
| Growth curve | `longitudinal.growth_curve` | a feature |
| Within/between coupling | `coupling.coupling` | outcome and predictor features |
| Lagged coupling | `coupling.lagged_coupling` | leading and following features |
| Intervention phase effects | `intervention.design_diagnostic`, `phase_effects`, `multilevel_phase_effect` | features |
| Person-specific VAR | `dynamics.make_panel`, `fit_var`, `granger_tests` | 2-4 daily streams or session features |

A refusal is a result: it is kept in the session and the report with the
package's reason (for example the multilevel phase effect in a blocked
design, where treatment is a function of time). Runs are cached, so repeating
one with the same inputs is instant.

### 6. Report

*Build report* produces a self-contained HTML page (figures embedded) and a
ZIP of CSVs. The report records the pipeline as well as the results: the
data imported, the mappings and item declarations, the alignment rules,
coverage and missing-value reasons with their warnings, the design and the
full catalogue of available and refused analyses, then every analysis run,
refusals included, with its warnings. The ZIP holds every table in full
(`pipeline/…` and `analyses/NN_<analysis>_<table>.csv`, plus each run's
messages).

## Limits

* EEG files are matched to sessions by start time and processed for
  spectral features; EEG connectivity maps are not computed from the GUI.
* fNIRS recordings are processed with the default pipeline and the
  task-versus-baseline contrast; use `fnirs.process_recordings` directly for
  other contrasts or QC thresholds.
* The learning module (`ml`) is not exposed in the GUI.
