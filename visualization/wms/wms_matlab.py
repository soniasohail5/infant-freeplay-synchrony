"""Standalone MATLAB win_synch-compatible WMS; import compute_wms(x, y, fs).

Requires numpy, scipy, matplotlib. The MATLAB source uses mod(phase,1)
and nbins edges (nbins-1 bins); these are intentionally reproduced in
mode='matlab'. mode='corrected' (default) wraps phase at 2*pi and uses exactly nbins bins.
"""
import argparse
import numpy as np
from scipy.io import loadmat, savemat
from numpy.lib.stride_tricks import sliding_window_view

from visualization.synchrony_gaps import paired_segments

from config.paths import OUTPUTS_DIR
from config.settings import NOMINAL_FPS
from visualization.wms.settings import (
    LOG_SPACING,
    MAX_CYCLES,
    MAX_FREQ,
    MIN_CYCLES,
    MIN_FREQ,
    OFFLINE_MODE,
    OFFLINE_NFREQS,
    WAVELET_LENGTH_SECONDS,
    WINDOW_SECONDS,
    WMS_MODES,
)


def compute_wms_from_signals(x, y, fs=NOMINAL_FPS, window_seconds=WINDOW_SECONDS,
                             minfreq=MIN_FREQ, maxfreq=MAX_FREQ,
                             mincycle=MIN_CYCLES, maxcycle=MAX_CYCLES, nfreqs=OFFLINE_NFREQS,
                             loglinear=LOG_SPACING, wavelet_length=WAVELET_LENGTH_SECONDS,
                             mode=OFFLINE_MODE, compute_median=False):
    """Compute WMS using the original Morlet transform and selectable entropy estimator.

    The original MATLAB code uses win=round(window_seconds*fs), win+1 phase samples/window,
    one-sample step, and output time=(win+1:n_data)/fs (right endpoint).
    corrected: phases modulo 2*pi, normalized to [0,1), with nbins bins.
    matlab: original phases modulo 1 radian, nbins-1 bins.
    """
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if x.shape != y.shape or x.size < 3:
        raise ValueError('x and y must be same-length 1D arrays')
    if fs <= 0 or not (0 < minfreq < maxfreq < fs/2):
        raise ValueError('Invalid fs/frequency limits')
    if mincycle <= 0 or maxcycle <= 0 or nfreqs < 1 or wavelet_length <= 0:
        raise ValueError('Invalid cycle count or frequency count')
    if mode not in WMS_MODES:
        raise ValueError('mode must be matlab or corrected')
    win = int(np.floor(window_seconds * fs + 0.5))  # MATLAB round for positive values
    if win < 2 or win >= x.size:
        raise ValueError('Window must be at least 2 samples and shorter than signal')
    nbins = int(np.floor(np.exp(0.626 + 0.4 * np.log(win - 1))))
    if nbins < 2:
        raise ValueError('Too few histogram edges')
    if loglinear == 1:
        freqs = np.geomspace(minfreq, maxfreq, nfreqs)
        cycles = np.geomspace(mincycle, maxcycle, nfreqs)
    elif loglinear in (0, 2):
        freqs = np.linspace(minfreq, maxfreq, nfreqs)
        cycles = np.linspace(mincycle, maxcycle, nfreqs)
    else:
        raise ValueError('loglinear must be 1 (log) or 0/2 (linear)')

    # Match MATLAB colon-generated time vector for standard 4-second / 30Hz settings.
    wave_time = np.arange(-wavelet_length / 2,
                          wavelet_length / 2 + 0.5/fs, 1/fs)
    n_wavelet = len(wave_time)
    if n_wavelet % 2 != 1:
        raise ValueError('MATLAB half_wavelet indexing requires an odd wavelet length')
    half = (n_wavelet - 1)//2
    n_windows = len(x) - win
    wt_x = np.full((nfreqs, len(x)), np.nan + 1j * np.nan)
    wt_y = np.full_like(wt_x, np.nan + 1j * np.nan)
    phase = np.full(wt_x.shape, np.nan)
    wms = np.full((nfreqs, n_windows), np.nan)
    coh = np.full_like(wms, np.nan)
    mean_phase = np.full_like(wms, np.nan)
    median_phase = np.full_like(wms, np.nan) if compute_median else None

    # Only score complete windows within a block. A gap exactly half the
    # window is eligible for interpolation.
    for segment, block_x, block_y in paired_segments(x, y, (win + 1) / 2):
        if len(block_x) <= win:
            continue
        block = _compute_segment(block_x, block_y, win, freqs, cycles, wave_time,
                                 half, nbins, mode, compute_median)
        windows = slice(segment.start, segment.stop - win)
        wt_x[:, segment], wt_y[:, segment], phase[:, segment] = block[:3]
        wms[:, windows], coh[:, windows], mean_phase[:, windows] = block[3:6]
        if compute_median:
            median_phase[:, windows] = block[6]

    # MATLAB time_synch = (win+1:n_data)/srate; right-edge time, not center.
    times = np.arange(win+1, len(x)+1)/fs
    return {'WMS': wms, 'phase_coherence': coh,
            'mean_relative_phase': mean_phase,
            'median_relative_phase': median_phase,
            'time': times, 'frequencies': freqs,
            'Infant_CWT': wt_x, 'Parent_CWT': wt_y,
            'relative_phase': phase, 'num_bins': nbins}



def _compute_segment(x, y, win, freqs, cycles, wave_time, half, nbins, mode, compute_median):
    n_wavelet = len(wave_time)
    nfreqs = len(freqs)
    nconv = n_wavelet + len(x) - 1
    x_fft = np.fft.fft(x, nconv)
    y_fft = np.fft.fft(y, nconv)
    wt_x = np.empty((nfreqs, len(x)), dtype=np.complex128)
    wt_y = np.empty_like(wt_x)
    for fi, freq in enumerate(freqs):
        s = cycles[fi] / (2*np.pi*freq)
        wavelet = np.exp(2j*np.pi*freq*wave_time) * np.exp(-wave_time**2/(2*s*s))
        wave_fft = np.fft.fft(wavelet, nconv)
        # MATLAB max(complex): max magnitude; if tied, choose max phase.
        mags = np.abs(wave_fft)
        candidates = np.flatnonzero(np.isclose(mags, mags.max(), rtol=1e-14, atol=0))
        idx = candidates[np.argmax(np.angle(wave_fft[candidates]))]
        wave_fft /= wave_fft[idx]
        wt_x[fi] = np.fft.ifft(wave_fft*x_fft)[half:half+len(x)]
        wt_y[fi] = np.fft.ifft(wave_fft*y_fft)[half:half+len(x)]

    phase = np.angle(wt_x*np.conj(wt_y))
    n_windows = len(x) - win
    wms = np.empty((nfreqs, n_windows))
    coh = np.empty_like(wms)
    mean_phase = np.empty_like(wms)
    median_phase = np.empty_like(wms) if compute_median else None
    edges = np.linspace(0, 1, nbins if mode == 'matlab' else nbins+1)
    smax = np.log(nbins)
    eps = np.finfo(float).eps

    # Sliding histogram counts via cumulative sums; equivalent to histogram
    # on each window, much faster than 780k np.histogram calls.
    for fi in range(nfreqs):
        ph = phase[fi]
        unit = np.mod(ph, 1.0) if mode == 'matlab' else np.mod(ph, 2*np.pi)/(2*np.pi)
        bins = np.searchsorted(edges, unit, side='right') - 1
        bins[unit == edges[-1]] = len(edges)-2
        bins = np.clip(bins, 0, len(edges)-2)
        counts = np.empty((len(edges)-1, n_windows), dtype=np.int32)
        for b in range(len(edges)-1):
            flags = (bins == b).astype(np.int32)
            cs = np.concatenate(([0], np.cumsum(flags)))
            counts[b] = cs[win+1:] - cs[:-(win+1)]
        p = counts / (win+1)
        entropy = -np.sum(p * np.log(p + eps), axis=0)
        wms[fi] = (smax - entropy)/smax
        z = np.exp(1j*ph)
        cz = np.concatenate(([0j], np.cumsum(z)))
        zmean = (cz[win+1:] - cz[:-(win+1)])/(win+1)
        coh[fi] = np.abs(zmean)**2
        mean_phase[fi] = np.angle(zmean)
        if compute_median:
            median_phase[fi] = np.median(sliding_window_view(ph, win+1), axis=1)

    return wt_x, wt_y, phase, wms, coh, mean_phase, median_phase


def compute_wms(x, y, fs=NOMINAL_FPS, **kwargs):
    """Standalone WMS function taking two 1D signals directly.

    Parameters
    ----------
    x, y : array-like
        Signals in the intended order (e.g. infant first, parent second).
        They must be equally long and uniformly sampled. Short gaps are
        interpolated and windows crossing long gaps return NaN.
    fs : float
        Sampling rate in Hz.
    **kwargs
        Parameters accepted by compute_wms_from_signals(), including
        window_seconds, minfreq, maxfreq, mincycle, maxcycle, nfreqs,
        loglinear, wavelet_length, mode, and compute_median.

    Returns
    -------
    dict
        WMS, relative_phase, frequencies, time, and other outputs.
    """
    return compute_wms_from_signals(x, y, fs=fs, **kwargs)


def plot_wms_heatmap(results, joint_name='Left Shoulder'):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(12, 6))
    im = ax.pcolormesh(results['time'], results['frequencies'],
                       results['WMS'], shading='auto', vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, label='WMS')
    ax.set(xlabel='Time (s; right edge of window)', ylabel='Frequency (Hz)',
           title=f'WMS: {joint_name}')
    ax.set_yscale('log')
    fig.tight_layout()
    return fig


def compare_to_matlab(mat, results):
    print('Python WMS shape:', results['WMS'].shape)
    for matlab_key, python_key in [('freqs2use', 'frequencies'),
                                   ('wt_theta', 'relative_phase'),
                                   ('synch', 'WMS'),
                                   ('wcoh', 'phase_coherence')]:
        if matlab_key not in mat:
            continue
        ref = np.asarray(mat[matlab_key]).ravel() if matlab_key == 'freqs2use' else np.asarray(mat[matlab_key])
        got = results[python_key]
        if ref.shape != got.shape:
            print(f'{matlab_key}: shape mismatch MATLAB {ref.shape}, Python {got.shape}')
            continue
        if matlab_key == 'wt_theta':
            err = np.angle(np.exp(1j*(got-ref)))
        else:
            err = got-ref
        print(f'{matlab_key}: max abs difference = {np.max(np.abs(err)):.6g}; '
              f'mean abs difference = {np.mean(np.abs(err)):.6g}')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--matlab', help='MAT file containing x and y arrays')
    ap.add_argument('--fs', type=float, default=NOMINAL_FPS)
    ap.add_argument('--mode', choices=WMS_MODES, default=OFFLINE_MODE)
    ap.add_argument('--save', default=OUTPUTS_DIR / "python_wms_results.mat")
    ap.add_argument('--plot', action='store_true')
    ap.add_argument('--window-seconds', type=float, default=WINDOW_SECONDS)
    ap.add_argument('--nfreqs', type=int, default=OFFLINE_NFREQS)
    args = ap.parse_args()

    if not args.matlab:
        ap.error('Supply --matlab input.mat, or import compute_wms from visualization.wms.wms_matlab')

    mat = loadmat(args.matlab)
    x, y = mat['x'].ravel(), mat['y'].ravel()
    results = compute_wms(x, y, fs=args.fs, mode=args.mode,
                          window_seconds=args.window_seconds, nfreqs=args.nfreqs)
    compare_to_matlab(mat, results)
    print('WMS shape:', results['WMS'].shape)
    print('WMS min/max:', np.nanmin(results['WMS']), np.nanmax(results['WMS']))
    savemat(args.save, {k: v for k, v in results.items() if v is not None})
    print('Saved:', args.save)
    if args.plot:
        import matplotlib.pyplot as plt
        plot_wms_heatmap(results)
        plt.show()


if __name__ == '__main__':
    main()
