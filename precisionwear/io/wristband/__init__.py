"""Wristband biosensors: canonical measures, device presets, column mapping and the reader.

Typical use::

    from precisionwear.io import wristband as wb
    m = wb.propose_mapping("hr_export.csv", "fitbit")   # inspect m.to_frame()
    m.set("bpm", measure="HeartRate")                    # correct what was guessed wrong
    streams = wb.read_wristband("hr_export.csv", "fitbit", mapping=m, tz="Europe/London")
    wb.save_preset(m.to_preset("our_fitbit", verified=True))
"""
from .mapping import ColumnEntry, ColumnMapping, propose_mapping
from .measures import MEASURES, Measure, get_measure, match_measure, measure_table
from .presets import (BUILTIN_PRESETS, BrandPreset, Target, available_presets, get_preset, load_preset,
                      preset_dir, preset_table, save_preset)
from .reader import read_wristband, rmssd_from_ibi

__all__ = [
    "BUILTIN_PRESETS", "MEASURES", "BrandPreset", "ColumnEntry", "ColumnMapping", "Measure", "Target",
    "available_presets", "get_measure", "get_preset", "load_preset", "match_measure", "measure_table",
    "preset_dir", "preset_table", "propose_mapping", "read_wristband", "rmssd_from_ibi", "save_preset",
]
