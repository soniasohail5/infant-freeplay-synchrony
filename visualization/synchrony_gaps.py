"""Gap handling for paired synchrony signals on an unchanged sample grid."""

import numpy as np


def runs(mask):
    """Return the half-open bounds of contiguous true runs."""
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return edges.reshape(-1, 2)


def interpolate_gaps(signal):
    """Fill missing samples linearly, using the nearest sample at either edge."""
    valid = np.isfinite(signal)
    if valid.all() or not valid.any():
        return signal.copy()
    samples = np.arange(signal.size)
    return np.interp(samples, samples[valid], signal[valid])


def paired_segments(x, y, max_gap):
    """Yield aligned blocks separated by runs longer than max_gap."""
    missing = ~np.isfinite(x) | ~np.isfinite(y)
    excluded = np.zeros(x.size, dtype=bool)
    for start, end in runs(missing):
        if end - start > max_gap:
            excluded[start:end] = True
    for start, end in runs(~excluded):
        yield slice(start, end), interpolate_gaps(x[start:end]), interpolate_gaps(y[start:end])
