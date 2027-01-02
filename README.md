# karun

[![tests](https://github.com/arahimpourjoungha/karun/actions/workflows/tests.yml/badge.svg)](https://github.com/arahimpourjoungha/karun/actions/workflows/tests.yml)

**Precision wearable neuroimaging: within-person analysis of densely sampled, multimodal fNIRS, EEG, physiology and EMA data.**

`karun` is a Python toolbox for studies that measure the *same people
many times* with several wearables at once: wristband biosensors, ecological
momentary assessment (EMA), wearable fNIRS and EEG. It brings every stream onto
one per-session time base, then analyses it with methods built for
many-session, single-person data. Every method is validated against planted
ground truth in a built-in simulator.

The name comes from the Karun river, which rises in the Bakhtiari Zagros of
Iran and gathers many streams into one; it also reads as a *kit for analysing
repeated multimodal N-of-1 data*. Up to version 0.3.2 the package was called
`precisionwear`.

```
 wristband CSV ─┐              ┌─ features: one value per person × session × measure
 EMA export   ──┤  io → align ─┤
 fNIRS (wnirs)──┤              └─ maps: per-session channel maps / connectivity
 EEG (OpenBCI)──┘                        │
                                         ▼
          design gating ── refuses analyses the study design cannot support
                                         │
   longitudinal   reliability of change (R_c) vs of differences (R_1F), IIV,
                  change detection, growth curves, session planner
   coupling       within- vs between-person, lagged, phase-moderated, time-varying
   intervention   phase effects, time-confound diagnostic, stepped-wedge model,
                  early response, cross-validated feature selection, multiverse
   dynamics       person-specific and multilevel VAR, cross-modal lagged chains
   ml             leakage-safe multimodal forecasting against strong baselines
   simulate       a full multimodal study with planted ground truth (and raw files)
```

fNIRS processing comes from [`wnirs`](https://github.com/arahimpourjoungha/wnirs).

## Why

Dense sampling changes which questions a study can answer, and several
standard tools give misleading answers when applied to it:

- **Reliability statistics treat change as error.** A measure that tracks real
  week-to-week change looks *unreliable* by test–retest standards.
  `karun` uses generalizability theory to estimate the reliability of
  within-person change (R_c) and of between-person differences (R_1F)
  separately.
- **Within- and between-person effects can have opposite signs.** A pooled
  correlation can get the sign wrong, so coupling analyses keep the two apart.
- **Treatment is confounded with time** whenever every treatment session comes
  after every baseline session. The toolbox measures this confound and warns
  about it. It provides estimators that stay valid only under the designs that
  allow them (staggered starts with a stepped-wedge model).
- **Streams need measure-specific alignment.** Sleep belongs to the night before
  a session, steps are summed and not averaged, and HRV is read before the
  session. One window for everything gives wrong values.
- **Zero-lag EEG connectivity fingerprints head shape, not brains.** The
  default connectivity measures are robust to volume conduction. The fNIRS
  counterpart is shared systemic physiology, removed by partial correlation on
  the short-separation channels.
- **Sessions are autocorrelated and unevenly spaced.** Mixed models can treat
  residuals as continuous-time AR(1); assuming independence inflated false
  positives up to 7-fold in simulation.
- **Variability is an outcome, not noise.** Location-scale models test whether
  treatment or time changes how much a person fluctuates, and estimate each
  person's volatility.
- **Designs should be planned by simulation.** The planner reports power,
  false-positive rate, bias, coverage and refusals for each candidate design.

## Validation (all synthetic, planted ground truth)

`python scripts/validation/run_all.py` reproduces every figure and table in
`paper/figures/` and `paper/results/` (about 45 min on a laptop; `--quick` takes about 3 min). Selected results:

![reliability](https://raw.githubusercontent.com/arahimpourjoungha/karun/main/paper/figures/e02_reliability.png)
*G-theory separates a measure that tracks change from a stable trait measure
(a), recovers planted R_c and R_1F across random designs (b–c), and the session
planner predicts how many sessions a target reliability needs (h).*

![coupling](https://raw.githubusercontent.com/arahimpourjoungha/karun/main/paper/figures/e05_coupling.png)
*The pooled slope has the wrong sign in every one of 300 simulated studies.
Separating within- and between-person effects recovers both correctly (a–b).
Lagged and phase-moderated coupling are recovered at the right lag and
strength, at nominal error rates (d–f).*

![intervention](https://raw.githubusercontent.com/arahimpourjoungha/karun/main/paper/figures/e06_intervention.png)
*Under drift, a naive treatment-vs-baseline test is significant about half the
time with no effect. Only the stepped-wedge model in a staggered design stays
valid under curved drift (a–c). Choosing "responsive" features on the same data
that test them inflates the effect; held-out selection does not (e–f).*

![eeg](https://raw.githubusercontent.com/arahimpourjoungha/karun/main/paper/figures/e08_eeg.png)
*People whose brains are identical but whose heads differ are "identified" by
zero-lag EEG connectivity (aec, coh, plv) and not by volume-conduction-robust
measures (b). With real individual coupling, the robust measures identify
people (c).*

The validation results (`paper/results/`) also record where methods fall short,
for example multilevel VAR autoregression under Nickell bias, and the small
headroom for forecasting above a person's own AR(1).

## Real data

`scripts/realdata/lifesnaps.py` runs karun on
[LifeSnaps](https://doi.org/10.5281/zenodo.7229547) (CC BY 4.0), 71 people
with a smartwatch and daily mood reports over about four months. It reports
how many days each measure needs before people can be told apart (one for
resting heart rate, several weeks for sleep and mood) and which day-level
measures track mood within people but not between them. Download the archive,
then pass the path of `daily_fitbit_sema_df_unprocessed.csv` with `--csv`.

`scripts/realdata/intergensynchrony.py` runs the fNIRS analyses on
[InterGenSynchrony](https://doi.org/10.18112/openneuro.ds008192.v1.0.5) (CC0),
122 adults recorded with a wireless fNIRS cap in six weekly sessions. It
reports the design gate's decisions, the reliability of change and of
differences for single channels and pooled maps, fingerprinting with and
without short-separation correction, regional test-retest ICCs, and the growth
and coupling of closeness ratings. It reads the SNIRF files with
`wnirs.io.read_snirf` (`pip install "wnirs[snirf]>=0.2.3"`). Download only the
`sub-*` folders and `sourcedata/hyperscanning/selfreport` (about 2.8 GB), then
pass the dataset folder with `--bids`.

`scripts/realdata/stieger2021_process.py` and `stieger2021_analyse.py` run
the EEG analyses on the brain-computer interface learning dataset of
[Stieger, Engel & He (2021)](https://doi.org/10.6084/m9.figshare.13123148):
62 adults with up to 11 laboratory EEG sessions each, 33 of them trained in
mindfulness between the first and second session. No licence is stated; cite
Stieger et al. (2021, *Scientific Data*) and Stieger et al. (2020, *Cerebral
Cortex*). The release is 377 GB, so the first script downloads one session at
a time, saves session-level EEG features, alpha connectivity (wPLI, imaginary
coherency, coherence, PLV) and BCI accuracy, and deletes the raw file; the
second merges the sessions and reports the design gate's decisions,
reliability and fingerprinting of robust against zero-lag connectivity,
test-retest ICCs, learning curves by arm, change detection and coupling of
alpha power with accuracy.

## Install

```bash
pip install karun            # core (brings wnirs from PyPI)
pip install "karun[ml,gui]"  # plus forecasting models and the browser GUI
pip install "karun[brain]"   # plus cortical renders of fNIRS maps and connectivity (nilearn)
```

For development:

```bash
git clone https://github.com/arahimpourjoungha/karun.git && cd karun
python -m venv .venv && source .venv/bin/activate
pip install -e ".[ml,dev,gui,brain]"
pytest                               # 452 tests
```

Python ≥ 3.10.

## Quick start

```python
import karun as kr

sim = kr.simulate_study(kr.simulate.demo_config(n_subjects=8))   # Study + planted truth
study = sim.study

from karun import align, longitudinal, coupling, intervention

# streams (wristband, EMA) -> one value per session, with a rule per measure
align.align(study, rules={"HRV_RMSSD": "previous_night"}, add=True)

kr.available_analyses(study)            # what this design supports, and why not

g = longitudinal.gtheory(study, ("fnirs", "NBack", "hbo_beta/task"))
g.Rc, g.R1F                             # reliability of change vs of differences

c = coupling.coupling(study, "fnirs:hbo_beta/task/dlPFC", "ema:happy")
c.table                                 # within- and between-person effects, separately

intervention.design_diagnostic(study)   # is treatment confounded with time?
```

From raw files to analyses, with every step checked against the simulator's
truth: `examples/end_to_end.py`. It reads wristband exports, REDCap-style EMA,
fNIRS headband recordings and OpenBCI EEG, aligns them, and runs the analyses.

## GUI

A browser front end is an optional extra:

```bash
pip install "karun[gui]"
karun gui                 # or: python -m karun.gui
```

![GUI](https://raw.githubusercontent.com/arahimpourjoungha/karun/main/docs/figures/gui/3_align.png)
*The Align stage on the simulator demo: a rule per measure, the coverage summary, and a warning that a nightly HRV summary is being read with an hour-scale window. Screenshots are regenerated by `scripts/gui_screenshots.py`.*

It walks a study through six stages in a left rail, each marked done, ready,
optional or locked:

1. **Import**: the simulator demo (subjects, sessions, staggered or blocked
   treatment starts, seed), a study folder, or uploaded files (wristband CSVs,
   EMA exports, fNIRS headband recordings, OpenBCI EEG, `participants.csv`).
2. **Map columns**: the proposed wristband column mapping as an editable
   table, brand presets, saving a corrected mapping as a user preset, and the
   EMA item declarations (direction, scale, rule).
3. **Align**: a rule per measure with the defaults filled in, then the
   coverage report: how many sessions got a value, why the others did not,
   and every alignment warning.
4. **Design**: the inferred design and why, the option to declare one, and
   the full list of analyses this design supports or refuses, with reasons.
5. **Analyses**: reliability, fingerprinting and G-theory on a map; change
   detection and growth on a feature; within/between and lagged coupling;
   intervention phase effects with the time-confound diagnostic; a
   person-specific VAR. Each shows its table, a figure and the package's
   warnings. A refusal is shown as a result, with its reason.
6. **Report**: one HTML file with every table and figure of the session, the
   alignment coverage and the design check, plus a ZIP of CSVs.

See [docs/gui.md](docs/gui.md).

## Package layout

| subpackage | contents |
|---|---|
| `io` | wristband readers with editable column mappings and brand presets; EMA reader (REDCap quirks, missing codes, item direction, compliance, composites) |
| `align` | rule catalogue (pre-/post-session windows, previous night, daily sum, nearest prompt, rolling mean …) with per-measure defaults and a coverage report |
| `fnirs` | adapter from `wnirs` recordings to features, maps and PFC-region summaries |
| `eeg` | OpenBCI/CSV readers, montages, preprocessing, band power, peak alpha, asymmetry, aperiodic exponent, connectivity (wPLI, imaginary coherence, orthogonalised AEC, …) |
| `design` | design inference, the analysis catalogue that gates every analysis, and a CONSORT-style study flow (enrolled → sessions → usable after QC, per phase) |
| `longitudinal` | reliability curve, fingerprinting, ICC, G-theory, IIV, change detection, growth curves, state/trait, state/trait/error of multi-item scales with state carry-over, session planner, mixed models with continuous-time AR(1) residuals, location-scale models of within-person variability |
| `coupling` | within/between coupling, per-person correlations, rmcorr, lagged coupling, phase moderation, time-varying coupling (TVEM) |
| `intervention` | phase effects with permutation baselines, time-confound diagnostic, order-adjusted and stepped-wedge estimators, domain comparison, early response, cross-validated responsive features, multiverse, EZ-diffusion and ex-Gaussian RT features, interrupted time series (level and slope change), clinically interpretable effect sizes (AUC, success-rate difference, NNT) |
| `dynamics` | person-specific VAR(p) with bootstrap and surrogate tests, multilevel VAR(1), cross-modal lagged chains |
| `ml` | daily panels, leakage guards, idiographic / pooled / sequence models, forward-chaining and leave-one-subject-out evaluation, modality ablation |
| `simulate` | generative multimodal study with planted ground truth, presets (null, demo, confounded, staggered), raw-file writers |
| `missing` | missingness diagnostics (does missingness depend on time, phase or the previous state?), compliance, delta-adjusted multiple imputation for MNAR sensitivity analysis |
| `planning` | simulation-based power, false-positive rate, bias, coverage and refusal rate per design; minimum-design search; power curves |
| `gui` | the optional browser front end (`karun gui`); its pipeline logic is importable without streamlit |

**A note on wristband presets:** the brand presets map vendor column names to
canonical measures. None has been verified against a real export from that
vendor yet, and each says so. Check the proposed mapping
(`io.wristband.propose_mapping`) on your files.

## Citation

A toolbox paper is in preparation. Until it appears, please cite the
platform paper behind the fNIRS methods:

> Rahimpour Jounghani A. *et al.* **Wearable fNIRS platform for dense sampling
> and precision functional neuroimaging.** *npj Digital Medicine* 8, 271 (2025).

To cite the software itself, use the Zenodo DOI
[10.5281/zenodo.25369996](https://doi.org/10.5281/zenodo.25369996) (all versions).
Citation metadata are in `CITATION.cff` (GitHub's "Cite this repository"
button reads it).

## Contributing

Bug reports and contributions are welcome; see `CONTRIBUTING.md` and the
`CODE_OF_CONDUCT.md`. Changes are listed in `CHANGELOG.md`.

## License

MIT, see `LICENSE`.
