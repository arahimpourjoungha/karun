"""A browser front end for precisionwear: a staged pipeline from files to a report.

Install the optional dependency and launch it::

    pip install "precisionwear[gui]"
    precisionwear gui                  # or: python -m precisionwear.gui

The app walks a study through six stages, each with its status in the left
rail: import (the simulator demo, a folder, or uploads), map columns, align,
design, analyses, report. The design stage comes before any analysis on
purpose: what the design cannot support is shown as refused, with the
package's reason, and is never silently skipped.

The logic lives in modules that do not import streamlit (:mod:`.session`,
:mod:`.sources`, :mod:`.editing`, :mod:`.analyses`, :mod:`.figures`,
:mod:`.report`); only ``app.py`` does, so ``import precisionwear`` never
pulls in the GUI's dependencies.
"""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from typing import Sequence

APP = Path(__file__).with_name("app.py")
INSTALL_HINT = 'The GUI needs streamlit: pip install "precisionwear[gui]"'


def launch(args: Sequence[str] = ()) -> int:
    """Run the app with ``streamlit run``; ``args`` go to streamlit (e.g. ``--server.port 8600``)."""
    if importlib.util.find_spec("streamlit") is None:
        print(INSTALL_HINT, file=sys.stderr)
        return 1
    return subprocess.call([sys.executable, "-m", "streamlit", "run", str(APP), *args])


__all__ = ["APP", "launch"]
