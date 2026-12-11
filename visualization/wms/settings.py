"""Frequency-band and estimator defaults shared by WMS entry points."""

from config.settings import NOMINAL_FPS
from visualization.settings import DEFAULT_DYAD_SIGNAL_FS

MIN_FREQ = 0.5
MAX_FREQ = 2.0
WINDOW_SECONDS = 4.0
WAVELET_LENGTH_SECONDS = 4.0
MIN_CYCLES = 3
MAX_CYCLES = 10
LOG_SPACING = 1
OFFLINE_MODE = "corrected"
OFFLINE_NFREQS = 120
WMS_FS = DEFAULT_DYAD_SIGNAL_FS
VIEWER_WMS_KWARGS = {
    "window_seconds": WINDOW_SECONDS,
    "minfreq": MIN_FREQ,
    "maxfreq": MAX_FREQ,
    "mincycle": MIN_CYCLES,
    "maxcycle": MAX_CYCLES,
    "nfreqs": 240,
    "loglinear": LOG_SPACING,
    "wavelet_length": WAVELET_LENGTH_SECONDS,
    "mode": "matlab",
    "compute_median": False,
}
