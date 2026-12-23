"""Plotting conventions shared by every figure: :mod:`karun.viz.style`.

The style module needs only matplotlib and is imported on first use.
:mod:`karun.viz.brain` (channel values and connectivity on the cortex) needs
the optional nilearn dependency and is imported explicitly:
``from karun.viz import brain``.
"""
from . import style

__all__ = ["style"]
