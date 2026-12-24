"""Smoke test of the paper's validation suite: every experiment runs in --quick mode and writes its files.

Numbers from a quick run are not checked (a handful of replicates); the full run is
``python scripts/validation/run_all.py``.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / "scripts" / "validation"


@pytest.mark.skipif(os.environ.get("KARUN_SKIP_SLOW") == "1", reason="slow smoke run disabled")
def test_quick_run_produces_every_file(tmp_path):
    pytest.importorskip("sklearn")  # E11 needs the [ml] extra
    pytest.importorskip("torch")
    sys.path.insert(0, str(SUITE))
    try:
        import run_all
        modules = [__import__(n) for n in run_all.EXPERIMENTS]
    finally:
        sys.path.remove(str(SUITE))
    env = dict(os.environ, MPLBACKEND="Agg")
    proc = subprocess.run([sys.executable, str(SUITE / "run_all.py"), "--quick", "--jobs", "4", "--out", str(tmp_path)],
                          capture_output=True, text=True, env=env, timeout=900)
    assert proc.returncode == 0, proc.stderr[-3000:]
    results, figures = tmp_path / "results", tmp_path / "figures"
    summary = json.loads((results / "summary.json").read_text())
    assert summary["settings"]["quick"] is True
    for m in modules:
        assert m.NAME in summary, m.NAME
        if "skipped" in summary[m.NAME]:      # E17 needs R with its reference packages
            continue
        for name in m.OUTPUTS:
            if name.endswith(".pdf/.png"):
                stem = name.removesuffix(".pdf/.png")
                for ext in ("pdf", "png"):
                    f = figures / f"{stem}.{ext}"
                    assert f.exists() and f.stat().st_size > 1000, f
            else:
                assert (results / name).exists(), name
    readme = (results / "README.md").read_text()
    assert all(m.NAME in readme for m in modules)
