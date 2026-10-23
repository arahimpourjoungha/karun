"""Wearable fNIRS in a Study: wnirs results as session features and maps.

:func:`process_recordings` runs the wnirs pipeline (read, preprocess, QC, GLM
and contrasts, connectivity) per recording and fills a
:class:`~precisionwear.Study`; :func:`add_recordings` does the second half for
results computed elsewhere. Per-channel contrast maps and connectivity
matrices go to ``Study.maps`` (for reliability and fingerprinting);
prefrontal subregion summaries, global connectivity and channel usability go
to ``Study.features``. Regions come from the MNI table shipped in
``precisionwear/data`` and are matched by source-detector pair.
"""
from .adapter import (MODALITY, TASK_CONTRAST, RecordingResult, add_recordings, contrast_vector, feature_name,
                      recording_features, recording_maps, task_contrast)
from .pipeline import Processed, ProcessingWarning, apply_qc, process_recordings
from .regions import assign_regions, region_summary, region_table

__all__ = [
    "MODALITY", "TASK_CONTRAST", "Processed", "ProcessingWarning", "RecordingResult", "add_recordings", "apply_qc",
    "assign_regions", "contrast_vector", "feature_name", "process_recordings", "recording_features",
    "recording_maps", "region_summary", "region_table", "task_contrast",
]
