"""Shared plumbing for the validation experiments: paths, command line, Monte Carlo, summaries.

Every experiment module defines

* ``NAME`` (file stem of its figure and tables), ``TITLE``;
* ``OUTPUTS``: published file name -> one-line description (collected into
  ``paper/results/README.md``);
* ``run(ctx) -> dict``: does the work, writes its files through ``ctx`` and
  returns the headline numbers that go into ``summary.json``.

Replicates are independent simulated studies seeded ``base_seed + replicate``
so that every number is reproducible, and they run in a process pool
(``--jobs``) with one BLAS thread per worker.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "tests", ROOT / "examples", ROOT / "scripts", Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from precisionwear.viz import style  # noqa: E402


@dataclass
class Context:
    """Where an experiment writes, how big it is, and how many workers it may use."""
    figures: Path
    results: Path
    quick: bool = False
    jobs: int = 1
    written: list[Path] = field(default_factory=list)

    def n(self, full: int, quick: int) -> int:
        """Replicate count: ``full`` normally, ``quick`` under ``--quick``."""
        return quick if self.quick else full

    def table(self, df: pd.DataFrame, name: str) -> Path:
        self.results.mkdir(parents=True, exist_ok=True)
        p = self.results / f"{name}.csv"
        df.to_csv(p, index=False, float_format="%.6g")
        self.written.append(p)
        return p

    def figure(self, fig, name: str) -> list[Path]:
        paths = style.save(fig, name, self.figures)
        self.written += paths
        return paths

    def map(self, fn: Callable, items: Sequence, *, chunksize: int = 1) -> list:
        """``[fn(x) for x in items]``, in a process pool when ``jobs > 1``."""
        items = list(items)
        if self.jobs <= 1 or len(items) < 2:
            return [_quiet(fn, x) for x in items]
        with ProcessPoolExecutor(max_workers=self.jobs) as pool:
            return list(pool.map(_quiet, [fn] * len(items), items, chunksize=chunksize))


def _quiet(fn: Callable, x):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(x)


def parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--quick", action="store_true", help="few replicates: a smoke run, numbers not stable")
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1), help="worker processes")
    p.add_argument("--out", type=Path, default=ROOT / "paper",
                   help="output root; figures go to <out>/figures, tables to <out>/results")
    return p


def context(args: argparse.Namespace) -> Context:
    return Context(figures=args.out / "figures", results=args.out / "results", quick=args.quick, jobs=args.jobs)


def main(module) -> dict:
    """Run one experiment module from the command line and merge its numbers into summary.json."""
    args = parser(module.__doc__.split("\n\n")[0]).parse_args()
    ctx = context(args)
    t0 = time.time()
    headline = module.run(ctx)
    headline["runtime_s"] = round(time.time() - t0, 1)
    update_summary(ctx.results, {module.NAME: headline})
    print(json.dumps(headline, indent=2, default=_json))
    return headline


def update_summary(folder: Path, entries: dict) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / "summary.json"
    old = json.loads(p.read_text()) if p.exists() else {}
    old.update(entries)
    p.write_text(json.dumps(old, indent=2, default=_json) + "\n")
    return p


def _json(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return None if not np.isfinite(x) else round(float(x), 4)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(type(x))


def r4(x) -> float | None:
    """A float rounded for the summary (None for NaN)."""
    x = float(x)
    return round(x, 4) if np.isfinite(x) else None


# ---- interval estimates ---------------------------------------------------------------------------

def wilson(k: np.ndarray | int, n: np.ndarray | int, level: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    """Wilson score interval for a binomial proportion k/n."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    z = stats.norm.ppf(0.5 + level / 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = k / n
        centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
        half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centre - half, centre + half


def rate(x: Iterable[bool]) -> dict:
    """Proportion of True with its Wilson 95% interval and n."""
    x = np.asarray(list(x), bool) if not isinstance(x, np.ndarray) else x.astype(bool)
    lo, hi = wilson(x.sum(), x.size)
    return {"rate": float(x.mean()) if x.size else np.nan, "lo": float(lo), "hi": float(hi), "n": int(x.size)}


def mean_ci(x: Iterable[float], level: float = 0.95) -> dict:
    """Mean with a t interval for the mean, the SD, and n (non-finite values dropped)."""
    x = np.asarray(list(x), float)
    x = x[np.isfinite(x)]
    if x.size < 2:
        return {"mean": float(x.mean()) if x.size else np.nan, "lo": np.nan, "hi": np.nan, "sd": np.nan,
                "n": int(x.size)}
    h = stats.t.ppf(0.5 + level / 2, x.size - 1) * x.std(ddof=1) / np.sqrt(x.size)
    return {"mean": float(x.mean()), "lo": float(x.mean() - h), "hi": float(x.mean() + h),
            "sd": float(x.std(ddof=1)), "n": int(x.size)}


def summarise(df: pd.DataFrame, by: Sequence[str], value: str, kind: str = "mean") -> pd.DataFrame:
    """One row per group of ``by``: mean (or rate) of ``value`` with its 95% interval."""
    fn = mean_ci if kind == "mean" else rate
    rows = [dict(zip(by, k if isinstance(k, tuple) else (k,))) | fn(g[value].to_numpy())
            for k, g in df.groupby(list(by), sort=True)]
    return pd.DataFrame(rows)


def subset_sessions(study, keep: pd.DataFrame):
    """A copy of ``study`` restricted to the (subject, session) pairs in ``keep``."""
    from precisionwear import Study
    key = set(zip(keep["subject"].astype(str), keep["session"].astype(str)))

    def sel(df):
        return df[[k in key for k in zip(df["subject"].astype(str), df["session"].astype(str))]]

    subjects = {s for s, _ in key}
    maps = {k: [m for m in v if (str(m.subject), str(m.session)) in key] for k, v in study.maps.items()}
    return Study(participants=study.participants[study.participants["subject"].isin(subjects)],
                 sessions=sel(study.sessions), features=sel(study.features),
                 streams=study.streams[study.streams["subject"].isin(subjects)],
                 maps={k: v for k, v in maps.items() if v}, meta=dict(study.meta))


ACTIVATION = ("fnirs", "NBack", "hbo_beta/task")
"""The fNIRS activation map family every brain-map experiment uses (31 long channels)."""


def brain_study(n_subjects: int, n_sessions: int, seed: int, activation=None, *, eeg: bool = False,
                groups: dict | None = None, **design):
    """A null-preset simulated study with one task, no minute-level wristband data and the given activation maps.

    ``activation`` is a :class:`~precisionwear.simulate.MapEffects` for
    :data:`ACTIVATION` (default: the null preset's). Other keywords are
    :class:`~precisionwear.simulate.DesignConfig` fields.
    """
    from precisionwear.simulate import null_config, simulate_study
    cfg = null_config(n_subjects=n_subjects, n_sessions=n_sessions, tasks=("NBack",), minute_coverage="none",
                      groups=groups or {"control": 1.0}, seed=seed, **design)
    cfg.brain.eeg = eeg
    if activation is not None:
        cfg.brain.fnirs_activation = activation
    return simulate_study(cfg)


def yerr(y, lo, hi) -> np.ndarray:
    """Asymmetric error-bar lengths for an interval (lo, hi) around y, clipped at zero."""
    y, lo, hi = (np.asarray(v, float) for v in (y, lo, hi))
    return np.clip(np.vstack([y - lo, hi - y]), 0, None)
