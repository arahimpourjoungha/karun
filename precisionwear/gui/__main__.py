"""``python -m precisionwear.gui [streamlit options]``."""
import sys

from . import launch

raise SystemExit(launch(sys.argv[1:]))
