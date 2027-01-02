# Changelog

All notable changes to `karun` (called `precisionwear` up to 0.3.2) are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[semantic versioning](https://semver.org/).

## [Unreleased]

## [0.6.0] - 2027-01-01

### Added
- `coupling.time_varying_coupling`: within-person coupling as a smooth
  function of time (a time-varying effect model on a cubic B-spline basis),
  with the time trend of the outcome removed, a pointwise 95% band, and a
  likelihood-ratio test against constant coupling; optional AR(1)/CAR(1)
  residuals. Gated: 10 ordered sessions per person. In simulations with a
  constant coupling the test rejected at 4.5-8% at a nominal 5%.
- `longitudinal.state_trait_error`: trait, occasion-specific state,
  item-specific trait and measurement error of a multi-item scale from the
  persons x occasions x items decomposition (the variance-component
  counterpart of latent state-trait models), for one item and for the item
  mean, with consistency and occasion specificity; and the state's lag-1
  carry-over corrected for measurement error and for person-mean centring
  (the trait-state-occasion question). Gated: two people.
- `intervention.exgauss_features` and `fit_exgauss`: ex-Gaussian reaction-time
  parameters (mu, sigma, tau) per subject, session and task, by maximum
  likelihood, as Study features.

No existing estimator changed.

## [0.5.5] - 2026-12-28

### Added
- `scripts/realdata/stieger2021_process.py` and `stieger2021_analyse.py`: the
  EEG analyses on repeated real recordings (the brain-computer interface
  learning dataset of Stieger, Engel & He, 2021; 62 adults with up to 11
  laboratory EEG sessions, 33 trained in mindfulness after the first). The
  first streams the 377 GB release one session at a time and keeps
  session-level features, alpha connectivity and BCI accuracy; the second
  reports the design gate, reliability and fingerprinting of robust against
  zero-lag connectivity, ICCs, learning curves by arm, change detection and
  coupling.

No estimator changed.

## [0.5.4] - 2026-12-27

### Added
- `scripts/realdata/intergensynchrony.py`: the fNIRS analyses on repeated real
  recordings (InterGenSynchrony, OpenNeuro ds008192, CC0; 122 adults, six
  weekly sessions with a wireless fNIRS cap): design gate, reliability of
  change and of differences for single elements and pooled maps,
  fingerprinting with and without short-separation correction, regional ICCs,
  and growth and coupling of closeness ratings with serially correlated
  residuals and people nested in pairs. Reads SNIRF files with
  `wnirs.io.read_snirf`.

### Changed
- Requires `wnirs>=0.2.3` (SNIRF reader).

### Fixed
- Without the `[ml]` extra, the forecasting models, `SequenceModel` and
  `fit_var(..., penalty="lasso")` now raise `MissingExtraError` (an
  `ImportError`) naming `pip install "karun[ml]"`, instead of a bare
  `ModuleNotFoundError`; the tests that need the extra are skipped when it is
  absent. Found by installing 0.5.3 from PyPI into a fresh environment
  without extras.

### Changed
- The E2 validation figure is split in two: the session-planning panels are
  now `e02_reliability_planning`.

## [0.5.3] - 2026-12-23

### Changed
- The interface's G-theory caveat no longer says that the one-element R_c is
  free of the independence assumption: it avoids the assumed noise reduction
  from averaging but is still inflated by correlated residuals and shared
  session artefacts.
- The interface's intervention summary reports whether shared period effects
  are estimable by design instead of "confounded: True/False", and states the
  assumptions that separating treatment from time still needs.
- The analyses stage explains that a passed design check means an analysis is
  allowed, not that it is well powered or calibrated.

### Validation
- E3 robustness figure: a legend in both heterogeneous-autocorrelation panels
  and clearer labels for the per-person error rates (results unchanged).

## [0.5.2] - 2026-12-23

### Added
- `change_detection(rho_pool='element')`: one AR(1) coefficient per element,
  pooled over people. A study-wide coefficient assumes the series share one
  carry-over; when it differs between people or elements, pooling within the
  group that shares it ('subject' or 'element') restores calibration (E3).

### Changed
- `karun gui` listens on localhost and turns off Streamlit's usage statistics
  unless those options are passed explicitly.
- The G-theory result in the interface warns that coefficients pooled over
  elements assume independent residuals and do not separate change from
  session artefacts shared by all elements.

### Validation
- E3 adds robustness settings for the AR(1) reference: coefficients that vary
  between people or channels, a mixture of changing and stable series, the
  number of series pooled, irregular session spacing, and spatially and
  serially correlated channels with per-test and per-person error rates.
- The LifeSnaps script adds a delta-adjusted (log-odds) sensitivity analysis
  for missing mood reports.

## [0.5.1] - 2026-12-23

### Fixed
- Graphical interface: running a second analysis in a session could raise
  `KeyError: unknown stage`, because the browser sent back the pipeline rail's
  previous label (whose status note had changed) instead of the stage id. Such
  a label is now mapped back to its stage.

## [0.5.0] - 2026-12-23

### Changed
- `change_detection` tests change against a stationary AR(1) bootstrap by
  default (`null='ar1'`), with one coefficient pooled over the study's series
  (`rho_pool='study'`), estimated from the residuals of the best change model
  and corrected for short-series bias by indirect inference. The shuffle null
  (`null='shuffle'`, the previous behaviour) treats autocorrelated noise as
  change: at a lag-one correlation of 0.6 it rejected a true null at about
  0.35-0.40, against about 0.05 for the pooled AR(1) null. A warning is raised
  when fewer than 10 series are pooled. Results gain a `rho` column.
- `gtheory` documents that R_c over many elements assumes residuals
  independent across elements and that the person x session component
  includes shared session artefacts.

### Fixed
- `missingness_diagnostics`: the leave-one-person-out refits started the
  person intercepts at zero next to the full fit's slopes, which could make
  the fit diverge (standard errors of order 1e15) when a time effect was
  large; refits now start from the full fit's intercepts.

### Validation
- E2 adds dependent channels (spatially correlated residuals and a shared
  session artefact); E3 adds a serial-correlation arm comparing the two
  nulls; E10 labels each check by what it can show, and calls the
  change-detection check inconclusive when neither group of people has steps
  called above the test's 5% false-positive rate.

## [0.4.4] - 2026-12-22

### Added
- `karun.viz.brain` (optional extra `karun[brain]`, nilearn): channel values on
  the fsaverage cortex (`surface_map`), the strongest channel-to-channel
  connections over a translucent cortex (`connectivity_map`) and the
  connectivity matrix ordered by region (`connectivity_matrix`). Channels are
  moved to the nearest cortical vertex and spread with a Gaussian kernel; a
  display convention, not a reconstruction.
- `align.effective_default`: the rule `align` will use for a measure given its
  data; the GUI's rule table now shows it.
- `paper/scripts/make_brain_maps.py`: the cortical-render figure of the paper.

### Changed
- A sensor measure with about one reading per day (a nightly HRV summary, a
  daily skin temperature) now defaults to `previous_night` instead of an
  hour-scale window that would miss most sessions, with a warning. EMA items
  are not affected.
- E9 figures redrawn in 2 x 2 layouts with the rule names on the axis.

## [0.4.3] - 2026-12-22

### Changed
- Default alignment rule for heart rate, HRV, EDA and the other continuous
  wristband channels (and for uncatalogued sensor channels) is now `during`,
  the session itself, instead of the two hours before it. The package is built
  for wristbands worn while the headband records, and in E9 the session window
  tracked the state at session start better than the pre-session window
  whenever a short window was the right choice. When no session has an end
  time, `align` falls back to `presession` with a warning. Pass
  `rules={"HeartRate": "presession"}` to keep the old behaviour.
- E9 figures label `during` as the heart-rate default; their numbers are
  unchanged.

## [0.4.2] - 2026-12-22

### Added
- Simulator: within-day state variation (`StateConfig.intraday_sd`,
  `intraday_minutes`), an Ornstein-Uhlenbeck deviation from the day's state
  that minute heart rate, step bouts and EMA responses follow. The truth
  records the state at each session's start (`visits["<state>_z_now"]`). Off
  by default, and simulated studies are unchanged when it is off.
- E9 part 2: which alignment rule tracks the state at session start as
  within-day variation grows (`e09_intraday.*`). The short windows beat a
  same-day mean only once within-day variation is about as large as (EMA) or
  twice (heart rate) the day-to-day variation.

### Changed
- All validation experiments rerun with `wnirs` 0.2.2. Results that use
  correlated random effects moved in the third or fourth decimal after the
  `fit_mixed` fix of `wnirs` 0.2.1; no conclusion changed.

## [0.4.1] - 2026-12-21

### Added
- `scripts/realdata/lifesnaps.py`: the package on a public dense-sampling
  dataset (LifeSnaps; 71 people, a smartwatch and daily mood over about four
  months): design gate, ICC against days averaged per measure, within- and
  between-person coupling with independent and CAR(1) residuals, and lagged
  coupling, with one figure.
- Wristband preset `webe` (WeBe vital values report), checked against a real
  export. Presets can now skip banner lines, drop untimed rows, treat zeros as
  missing in named columns and ignore columns.

### Fixed
- `icc_curve` on a single measure returned an empty table. The fix is in
  `wnirs` 0.2.2, now the minimum version.

## [0.4.0] - 2026-12-20

### Changed
- Renamed from `precisionwear` to `karun`, after the Karun river, which rises
  in the Bakhtiari Zagros. Install with `pip install karun` and import with
  `import karun as kr`; the command-line entry point is `karun`, the
  exceptions are `KarunError` and `KarunWarning`, and the environment
  variables start with `KARUN_`. The code is otherwise unchanged from 0.3.2.
  The `precisionwear` releases stay on PyPI.

## [0.3.2] - 2026-12-18

### Added
- Validation experiment E17: the same synthetic data fitted by precisionwear
  and by reference R implementations (`lme4`, `nlme`, `vars`, `psych`) for
  nine model types. Estimates agree to within 1e-4 relative, and
  log-likelihoods to within 2e-6. E17 is skipped when R or those packages are
  missing.

### Fixed
- Multilevel VAR with correlated random effects could stop short of the
  optimum. The fix is in `wnirs` 0.2.1 (`fit_mixed`), now the minimum
  required version.

## [0.3.1] - 2026-12-18

### Added
- Continuous integration on Python 3.10–3.12 (tests and pyflakes).
- Citation metadata, contributing guide, code of conduct and this changelog.
- Releases are published to PyPI and archived on Zenodo.

### Changed
- Depends on `wnirs>=0.2` from PyPI instead of a git URL, so
  `pip install precisionwear` works.

### Removed
- Stale build artefacts that had been committed under `build/`.

## [0.3.0] - 2026-12-04

### Added
- Mixed models accept continuous-time AR(1) / AR(1) residuals
  (`residual="car1"|"ar1"`), wired into coupling, phase moderation, growth
  curves and the intervention estimators (validation E13).
- Mixed-effects location-scale models and single-person heteroscedastic models
  for treatment effects on within-person variability (E14).
- Interrupted time series (level and slope change) per person and multilevel;
  AUC / SRD / NNT effect sizes; missingness diagnostics and delta-adjusted
  multiple imputation; CONSORT-style study flow (E15).
- Simulation-based power and design planner with refusal, bias, coverage and
  false-positive reporting (E16).
- Resting-state fNIRS simulator with planted zero-lag and lagged connectivity,
  shared systemic physiology and motion, and validation E12.

### Changed
- A concurrent untreated control arm now identifies the time course, so
  blocked switches with controls are no longer refused.
- GUI tables are sized to their rows.

## [0.2.0] - 2026-10-23

### Added
- Browser GUI (`precisionwear gui`): staged import, column mapping, alignment,
  design, analyses and report; optional dependency group `gui`.

### Changed
- Readers take a subject id from a folder only when the whole folder name is
  an id (`1001`, `sub-1001`, `P1001`).
- Fingerprinting and the ICC curve are offered for two-session test-retest
  studies under the group design.

## [0.1.0] - 2026-10-23

### Added
- First release: wristband and EMA readers with per-measure alignment, fNIRS
  via `wnirs`, EEG with volume-conduction-robust connectivity, design gating,
  reliability of change versus differences, change detection, growth curves,
  within/between and lagged coupling, intervention effects with a
  time-confound diagnostic and a stepped-wedge estimator, person-specific and
  multilevel VAR, leakage-safe multimodal forecasting, and a generative
  simulator with planted ground truth.

[Unreleased]: https://github.com/arahimpourjoungha/karun/compare/v0.5.4...HEAD
[0.5.4]: https://github.com/arahimpourjoungha/karun/compare/v0.5.3...v0.5.4
[0.5.3]: https://github.com/arahimpourjoungha/karun/compare/v0.5.2...v0.5.3
[0.5.2]: https://github.com/arahimpourjoungha/karun/compare/v0.5.1...v0.5.2
[0.5.1]: https://github.com/arahimpourjoungha/karun/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/arahimpourjoungha/karun/compare/v0.4.4...v0.5.0
[0.4.4]: https://github.com/arahimpourjoungha/karun/compare/v0.4.3...v0.4.4
[0.4.3]: https://github.com/arahimpourjoungha/karun/compare/v0.4.2...v0.4.3
[0.4.2]: https://github.com/arahimpourjoungha/karun/compare/v0.4.1...v0.4.2
[0.4.1]: https://github.com/arahimpourjoungha/karun/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/arahimpourjoungha/karun/compare/v0.3.2...v0.4.0
[0.3.2]: https://github.com/arahimpourjoungha/karun/compare/v0.3.1...v0.3.2
[0.3.1]: https://github.com/arahimpourjoungha/karun/compare/a1374a0...v0.3.1
[0.3.0]: https://github.com/arahimpourjoungha/karun/commit/43f9f27
[0.2.0]: https://github.com/arahimpourjoungha/karun/commit/8ecdd79
[0.1.0]: https://github.com/arahimpourjoungha/karun/commit/a8b721e
