"""A browser front end for karun: a staged pipeline from files to a report.

Install the optional dependency and launch it::

    pip install "karun[gui]"
    karun gui                  # or: python -m karun.gui

The app walks a study through six stages, each with its status in the left
rail: import (the simulator demo, a folder, or uploads), map columns, align,
design, analyses, report. The design stage comes before any analysis on
purpose: what the design cannot support is shown as refused, with the
package's reason, and is never silently skipped.

The logic lives in modules that do not import streamlit (:mod:`.session`,
:mod:`.sources`, :mod:`.editing`, :mod:`.analyses`, :mod:`.figures`,
:mod:`.report`); only ``app.py`` does, so ``import karun`` never
pulls in the GUI's dependencies.
"""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from typing import Sequence

APP = Path(__file__).with_name("app.py")
INSTALL_HINT = 'The GUI needs streamlit: pip install "karun[gui]"'


# The app holds study data, so by default it listens only on this computer and sends no usage statistics;
# either can be overridden by passing the option explicitly.
PRIVATE_DEFAULTS = (("--server.address", "localhost"), ("--browser.gatherUsageStats", "false"))


def streamlit_args(args: Sequence[str] = ()) -> list[str]:
    """``args`` with the private defaults added for any option the caller did not set."""
    args = list(args)
    given = {a.split("=", 1)[0] for a in args if a.startswith("--")}
    for opt, value in PRIVATE_DEFAULTS:
        if opt not in given:
            args += [opt, value]
    return args


def launch(args: Sequence[str] = ()) -> int:
    """Run the app with ``streamlit run``; ``args`` go to streamlit (e.g. ``--server.port 8600``)."""
    if importlib.util.find_spec("streamlit") is None:
        print(INSTALL_HINT, file=sys.stderr)
        return 1
    return subprocess.call([sys.executable, "-m", "streamlit", "run", str(APP), *streamlit_args(args)])


__all__ = ["APP", "PRIVATE_DEFAULTS", "launch", "streamlit_args"]
