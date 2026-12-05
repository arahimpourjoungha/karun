"""Simulation-based power, error rates and design search.

For every design cell and replicate, :func:`power_analysis` simulates one
study under the scenario and one under each analysis's null (the same seed,
so the two share schedule and noise: common random numbers make the power
and false-positive estimates of a cell directly comparable), runs each
analysis through its :class:`~precisionwear.planning.adapters.Adapter`, and
summarises per cell and analysis:

power           share of replicates (among those the analysis answered)
                rejecting at ``alpha`` under the scenario
fpr             the same under the null scenario
bias, rmse      estimate - planted value (scenario units)
emp_se          SD of the estimates across replicates
mean_se         average of the analysis's own SE (compare with emp_se)
coverage        share of intervals containing the planted value
refusal_rate    share refused by the design gate (DesignError)
failure_rate    share that errored (too few data, singular fits)
warning_rate    share in which the package warned about the design (e.g. a
                TimeConfoundWarning)
*_mcse          Monte-Carlo standard errors of the above
verdict         'ok', or what is wrong: 'refused' (the design cannot answer
                the question), 'inflated FPR', 'biased', 'under-covers'

The verdict is the point. A blocked design under drift does not have "low
power" for a treatment effect: either the analysis refuses (a free time
course absorbs the effect) or it answers with a bias that no number of
people removes and a false-positive rate far above alpha. Power is reported
for such cells but should not be read; :func:`minimum_design` passes over
cells that are refused, fail, inflate false positives or are biased.

Monte-Carlo error. With R replicates a power near 0.8 has an MC SE of about
``sqrt(0.16 / R)`` (0.028 at R = 200); a false-positive rate near 0.05 has
``sqrt(0.0475 / R)`` (0.015 at R = 200). The verdict flags a departure only
when it exceeds two MC SEs (and, for bias, ``bias_tol``).
"""
from __future__ import annotations

import os
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd

from .adapters import Adapter, AnalysisSettings, Estimate, get_adapter, run_adapter
from .analytic import analytic
from .generate import Engine, generate
from .scenario import DESIGN_COLUMNS, Design, Scenario

THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


@dataclass
class PowerResult:
    """``table``: one row per design cell x analysis (see the module docstring); ``replicates``: one row
    per cell x replicate x hypothesis ('effect'/'null') x analysis."""
    table: pd.DataFrame
    replicates: pd.DataFrame
    scenario: Scenario
    alpha: float


def replicate_seed(seed: int, design: Design, rep: int) -> int:
    """Seed of one replicate: depends on the base seed, the design cell and the replicate only.

    The cell enters through a checksum of its fields, so adding cells to a
    grid, reordering it or changing ``n_jobs`` never changes another cell's
    numbers.
    """
    cell = zlib.crc32(repr(sorted(design.key().items())).encode())
    return int(np.random.SeedSequence([int(seed), cell, int(rep)]).generate_state(1)[0])


def _one(task: tuple) -> list[dict]:
    """All analyses of one design cell and replicate, under the scenario and under each null."""
    ci, design, rep, scenario, adapters, settings, engine, with_null = task
    seed = replicate_seed(settings.seed, design, rep)
    st = AnalysisSettings(alpha=settings.alpha, fast=settings.fast, seed=seed)
    variants: dict[str, tuple[Scenario, list[Adapter]]] = {"effect": (scenario, list(adapters))}
    for a in adapters:
        if with_null and a.null is not None:
            ns = a.null(scenario)
            key = repr(ns)
            variants.setdefault(key, (ns, []))[1].append(a)
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        skeleton = None
        for key, (sc, ads) in variants.items():
            gen = generate(sc, design, seed, engine=engine, skeleton=skeleton)
            skeleton = gen.skeleton
            for a in ads:
                if a.needs_treatment and design.schedule == "none":
                    est = Estimate(refused=True, reason="the design schedules no treatment")
                else:
                    est = run_adapter(a, gen, st)
                truth = a.truth(gen) if key == "effect" else 0.0
                rows.append(dict(cell=ci, rep=rep, hypothesis="effect" if key == "effect" else "null",
                                 analysis=a.name, truth=truth, **{k: v for k, v in asdict(est).items()
                                                                  if k != "extra"}, **est.extra))
    return rows


@contextmanager
def _single_threaded():
    """One BLAS thread per worker process (set before the workers start and import numpy)."""
    old = {v: os.environ.get(v) for v in THREAD_VARS}
    os.environ.update({v: "1" for v in THREAD_VARS})
    try:
        yield
    finally:
        for v, x in old.items():
            if x is None:
                os.environ.pop(v, None)
            else:
                os.environ[v] = x


def _map(fn: Callable, tasks: list, n_jobs: int) -> list:
    if n_jobs == 1 or len(tasks) < 2:
        return [fn(t) for t in tasks]
    if n_jobs < 1:
        n_jobs = os.cpu_count() or 1
    chunk = max(1, len(tasks) // (4 * n_jobs))
    with _single_threaded(), ProcessPoolExecutor(max_workers=n_jobs) as pool:
        return list(pool.map(fn, tasks, chunksize=chunk))


def power_analysis(scenario: Scenario, design_grid: Design | Iterable[Design],
                   analysis: str | Adapter | Sequence[str | Adapter] = "phase_period", *, n_rep: int = 200,
                   alpha: float = 0.05, seed: int = 0, n_jobs: int = 1, fast: bool = False,
                   engine: Engine = "maps", with_null: bool = True, bias_tol: float = 0.1) -> PowerResult:
    """Power, false-positive rate, bias, coverage and refusal rate of analyses over a design grid.

    Parameters
    ----------
    scenario : Scenario
        Effects to plant, in within-person SD units of the outcome region.
    design_grid : Design or iterable of Design
        Cells to evaluate (see :func:`~precisionwear.planning.design_grid`).
    analysis : str, Adapter or a sequence of them
        Registered adapter names (``phase_period``, ``phase_period_ar1``, ``phase_linear``,
        ``order_adjusted``, ``prepost``, ``coupling``, ``change_detection``,
        ``gtheory_rc``, ``fingerprint``) or Adapter objects. Several analyses
        are run on the same simulated studies.
    n_rep : int
        Replicates per cell (and per null).
    alpha : float
    seed : int
        Base seed; each replicate's seed depends only on it, the cell and
        the replicate number (:func:`replicate_seed`).
    n_jobs : int
        Worker processes (``-1``: all cores); results do not depend on it.
    fast : bool
        Fewer permutations in permutation-based analyses (see
        :class:`~precisionwear.planning.adapters.AnalysisSettings`).
    engine : {'maps', 'simulate'}
        ``'maps'`` simulates only what the analyses read (identical maps,
        several times faster); ``'simulate'`` runs the full simulator.
    with_null : bool
        Also simulate each analysis's null scenario (the false-positive
        rate); False halves the cost when only power is wanted.
    bias_tol : float
        Smallest bias, in scenario units, that the verdict calls 'biased'.

    Returns
    -------
    PowerResult
    """
    designs = [design_grid] if isinstance(design_grid, Design) else list(design_grid)
    if not designs:
        raise ValueError("The design grid is empty.")
    items = [analysis] if isinstance(analysis, (str, Adapter)) else list(analysis)
    adapters = tuple(get_adapter(a) for a in items)
    settings = AnalysisSettings(alpha=alpha, fast=fast, seed=seed)
    # largest cells first, so that the pool is not left waiting on them at the end; order does not affect results
    order = sorted(range(len(designs)), key=lambda i: -designs[i].n_subjects * designs[i].n_sessions)
    tasks = [(ci, designs[ci], r, scenario, adapters, settings, engine, with_null) for ci in order
             for r in range(n_rep)]
    R = pd.DataFrame([row for rows in _map(_one, tasks, n_jobs) for row in rows])
    cells = pd.DataFrame([d.key() for d in designs]).rename_axis("cell").reset_index()
    R = cells.merge(R, on="cell")
    table = summarise(R, designs, scenario, alpha, bias_tol)
    return PowerResult(table=table, replicates=R, scenario=scenario, alpha=alpha)


def _rate(x: pd.Series) -> tuple[float, float]:
    x = x.dropna().astype(float)
    if not len(x):
        return np.nan, np.nan
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else np.nan


def summarise(R: pd.DataFrame, designs: list[Design], scenario: Scenario, alpha: float,
              bias_tol: float = 0.1) -> pd.DataFrame:
    """The per cell x analysis table of :func:`power_analysis` from its replicate rows."""
    rows = []
    for (ci, name), g in R.groupby(["cell", "analysis"], sort=True):
        e, n = g[g["hypothesis"] == "effect"], g[g["hypothesis"] == "null"]
        ok_e = e[~e["refused"] & ~e["failed"]]
        ok_n = n[~n["refused"] & ~n["failed"]]
        truth = float(e["truth"].iloc[0]) if len(e) else np.nan
        err = ok_e["estimate"] - ok_e["truth"]
        power, power_se = _rate(ok_e["reject"])
        fpr, fpr_se = _rate(ok_n["reject"])
        cover = ((ok_e["lo"] <= ok_e["truth"]) & (ok_e["truth"] <= ok_e["hi"])).where(ok_e["lo"].notna())
        coverage, coverage_se = _rate(cover)
        refusal = float(e["refused"].mean())
        reasons = e.loc[e["refused"] | e["failed"], "reason"]
        bias, bias_se = (float(err.mean()), float(err.std(ddof=1) / np.sqrt(len(err)))) if len(err) > 1 \
            else (np.nan, np.nan)
        row = designs[ci].key() | dict(
            analysis=name, n_rep=len(e), truth=truth, power=power, power_mcse=power_se, fpr=fpr, fpr_mcse=fpr_se,
            bias=bias, bias_mcse=bias_se, rmse=float(np.sqrt(np.mean(err**2))) if len(err) else np.nan,
            emp_se=float(ok_e["estimate"].std(ddof=1)) if len(ok_e) > 1 else np.nan,
            mean_se=float(ok_e["se"].mean()), coverage=coverage, coverage_mcse=coverage_se,
            refusal_rate=refusal, failure_rate=float(e["failed"].mean()), warning_rate=float(e["warned"].mean()),
            reason=reasons.mode().iloc[0] if len(reasons) else "")
        a = analytic(name, scenario, designs[ci], alpha)
        row["power_analytic"] = a.get("power", np.nan)
        row["se_analytic"] = a.get("se_true", np.nan)
        row["expected_analytic"] = a.get("expected", np.nan)
        row["verdict"] = verdict(row, alpha, bias_tol)
        rows.append(row)
    return pd.DataFrame(rows)


def verdict(row: dict, alpha: float, bias_tol: float = 0.1) -> str:
    """'ok' or the semicolon-separated list of problems of one table row."""
    if row["refusal_rate"] >= 0.5:
        return "refused"
    flags = []
    if row["failure_rate"] >= 0.5:
        flags.append("fails")
    n_null = row["n_rep"]
    if np.isfinite(row["fpr"]) and row["fpr"] > alpha + 2 * np.sqrt(alpha * (1 - alpha) / max(n_null, 1)):
        flags.append("inflated FPR")
    b, bse = row["bias"], row["bias_mcse"]
    if np.isfinite(b) and abs(b) > max(bias_tol, 2 * (bse if np.isfinite(bse) else 0.0)):
        flags.append("biased")
    cov, cse = row["coverage"], row["coverage_mcse"]
    if np.isfinite(cov) and cov < 1 - alpha - max(0.05, 2 * (cse if np.isfinite(cse) else 0.0)):
        flags.append("under-covers")
    return "; ".join(flags) if flags else "ok"


def default_cost(design: Design) -> float:
    """Sessions run in total, plus the equivalent of four sessions per person for enrolment."""
    return design.n_subjects * (design.n_sessions + 4)


def minimum_design(scenario: Scenario, design_grid: Iterable[Design], analysis: str | Adapter = "phase_period",
                   *, target_power: float = 0.8, cost: Callable[[Design], float] = default_cost,
                   conservative: bool = False, exclude: Sequence[str] = ("refused", "fails", "inflated FPR", "biased"),
                   screen: bool = True, screen_margin: float = 0.25, keep_per_row: int = 3, n_top: int = 10,
                   **kwargs) -> pd.DataFrame:
    """The cheapest designs that reach ``target_power`` with a trustworthy analysis.

    Every cell of ``design_grid`` whose verdict carries none of the
    ``exclude`` flags and whose simulated power is at least ``target_power``
    (its lower 95 % MC bound with ``conservative``) is feasible; the
    ``n_top`` cheapest by ``cost`` are returned, cheapest first. By default
    an interval that under-covers does not exclude a design (the test can
    still hold its level under the null); it stays visible in ``verdict``.

    Screening. Where a closed-form approximation exists
    (:mod:`~precisionwear.planning.analytic`) and ``screen`` is set, cells
    whose approximate power is below ``target_power - screen_margin`` are not
    simulated, and among cells that differ only in ``n_subjects`` just the
    ``keep_per_row`` smallest remaining ones are: power grows with people, so
    larger cells in a row cost more without being needed. The approximation
    only decides what to simulate; feasibility is always judged on the
    simulation.

    Other keyword arguments go to :func:`power_analysis`.

    Returns
    -------
    DataFrame
        The feasible rows of the power table plus ``cost``, sorted by cost;
        ``attrs['evaluated']`` holds the full table of simulated cells.
    """
    designs = list(design_grid)
    name = analysis if isinstance(analysis, str) else analysis.name
    alpha = kwargs.get("alpha", 0.05)
    if screen and analytic(name, scenario, designs[0], alpha).get("power") is not None:
        designs = _screen(designs, scenario, name, alpha, target_power - screen_margin, keep_per_row)
    res = power_analysis(scenario, designs, analysis, **kwargs)
    T = res.table.assign(cost=[cost(Design(**_design_fields(r))) for r in res.table.to_dict("records")])
    p = T["power"] - (1.96 * T["power_mcse"].fillna(0) if conservative else 0.0)
    bad = T["verdict"].str.split("; ").apply(lambda f: bool(set(f) & set(exclude)))
    feasible = T[~bad & (p >= target_power)].sort_values(["cost", "n_subjects"])
    out = feasible.head(n_top).reset_index(drop=True)
    out.attrs["evaluated"] = T
    return out


def _design_fields(row: dict) -> dict:
    d = {k: row[k] for k in DESIGN_COLUMNS}
    d["switch_window"] = tuple(float(x) for x in str(d["switch_window"]).split("-"))
    return d


def _screen(designs: list[Design], scenario: Scenario, name: str, alpha: float, floor: float,
            keep: int) -> list[Design]:
    rows: dict[tuple, list[Design]] = {}
    for d in sorted(designs, key=lambda d: d.n_subjects):
        p = analytic(name, scenario, d, alpha).get("power", np.nan)
        if np.isfinite(p) and p < floor:
            continue
        key = tuple(v for k, v in d.key().items() if k != "n_subjects")
        if len(rows.setdefault(key, [])) < keep:
            rows[key].append(d)
    kept = [d for ds in rows.values() for d in ds]
    if not kept:
        raise ValueError("No design in the grid comes near the target power by the analytic approximation; "
                         "widen the grid or set screen=False.")
    return kept
