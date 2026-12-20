"""``python -m karun.gui [streamlit options]``."""
import sys

from . import launch

raise SystemExit(launch(sys.argv[1:]))
