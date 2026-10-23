"""Readers that turn device and survey exports into canonical long streams.

:mod:`precisionwear.io.wristband` reads wearable biosensor exports through
device presets and an editable column mapping; :mod:`precisionwear.io.ema`
reads ecological momentary assessment exports, tracks compliance and builds
direction-aware composites. Both return the
:data:`precisionwear.core.STREAM_COLUMNS` table, with timestamps as naive local
wall-clock times (see :mod:`precisionwear.io._common` for the time-zone policy).
"""
from . import ema, wristband
from ._common import AmbiguousDateWarning, ReaderWarning, TimeZoneWarning, parse_timestamps
from .ema import EMAItem, compliance, composite, item_catalogue, orient, read_ema, reverse_code
from .wristband import propose_mapping, read_wristband

__all__ = [
    "AmbiguousDateWarning", "EMAItem", "ReaderWarning", "TimeZoneWarning", "compliance", "composite", "ema",
    "item_catalogue", "orient", "parse_timestamps", "propose_mapping", "read_ema", "read_wristband",
    "reverse_code", "wristband",
]
