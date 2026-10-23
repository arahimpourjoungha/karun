"""EEG: reading, preprocessing, spectral features and volume-conduction-aware connectivity.

Typical use::

    from precisionwear import eeg
    recs = [eeg.read_openbci(f, montage="around-ear", subject=s, session=k) for f, s, k in files]
    study = eeg.eeg_study(recs, measures=("wpli", "imcoh"), bands=("alpha", "theta"),
                          preprocess_kw={"mains": 60})
    # study.features: band power, peak alpha, asymmetry, aperiodic exponent per session
    # study.maps[("eeg", "rest", "wpli_alpha")]: connectomes for wnirs.analysis.reliability / gtheory
    # study.maps[("eeg", "rest", "alpha_log_abs")]: per-channel log10 band power, the most reliable map

Connectivity defaults to measures that instantaneous mixing cannot produce;
see :mod:`precisionwear.eeg.connectivity` for why that matters most of all for
individual-differences and fingerprinting questions.
"""
from .connectivity import (MEASURES, ConnMeasure, Connectivity, VolumeConductionWarning, connectivity,
                           connectivity_set, measure_catalogue, robust_measures, volume_conduction_check)
from .features import BANDS, InsufficientDataError, SpectralFeatures, spectral_features
from .montages import MONTAGES, Montage, MontageWarning, get_montage, match_montage
from .preprocess import (ArtefactReport, ArtefactWarning, MainsWarning, ReferenceWarning, bandpass,
                         detect_bad_channels, detect_mains, flag_artefacts, notch, preprocess, rereference)
from .recording import EEGFormatError, EEGRecording, TimingWarning, read_eeg_csv, read_openbci
from .sessions import (SkippedRecordingWarning, connectivity_map_name, connectivity_maps, eeg_study,
                       power_map_name)

__all__ = [
    "MEASURES", "ConnMeasure", "Connectivity", "VolumeConductionWarning", "connectivity", "connectivity_set",
    "measure_catalogue", "robust_measures", "volume_conduction_check",
    "BANDS", "InsufficientDataError", "SpectralFeatures", "spectral_features",
    "MONTAGES", "Montage", "MontageWarning", "get_montage", "match_montage",
    "ArtefactReport", "ArtefactWarning", "MainsWarning", "ReferenceWarning", "bandpass", "detect_bad_channels",
    "detect_mains", "flag_artefacts", "notch", "preprocess", "rereference",
    "EEGFormatError", "EEGRecording", "TimingWarning", "read_eeg_csv", "read_openbci",
    "SkippedRecordingWarning", "connectivity_map_name", "connectivity_maps", "eeg_study", "power_map_name",
]
