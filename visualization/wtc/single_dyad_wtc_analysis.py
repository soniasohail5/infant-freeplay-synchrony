import os
import glob
import numpy as np
import pycwt as wavelet
import matplotlib
import matplotlib.pyplot as plt
from scipy.io import loadmat
from scipy.signal import detrend
from config.paths import IMAGES_DIR
from preprocessing.missing_gaps_stats import get_video_name, get_dyad_number
from visualization.synchrony_gaps import interpolate_gaps, paired_segments, runs
from config.settings import DESIRED_JOINT_INDICES, DESIRED_JOINT_NAMES, VIDEO_DURATION_SECONDS
from visualization.settings import MOVEMENT_PATH as keypoints_dir
from visualization.wtc.settings import (
    DJ,
    FREQUENCY_TICKS,
    MIN_SCALE_MULTIPLIER,
    PHASE_SCALE_STEP,
    PHASE_TIME_STEP,
    SIGNIFICANCE_LEVEL,
)

'''
Synchrony analysis of dyads using Wavelet Transform Coherence (WTC)
- Done for each joint of each dyad
- GCWT can be used at some point to combine related joints to 
minimize the number of computations done

'''

mother = wavelet.Morlet(8) # taken from Fujiwara paper
MORLET_STD = 1/np.sqrt(2) # standard deviation of the Morlet wavelet (used for computing the minimum number of frames needed for wavelet analysis)

def clear_pycwt_cache(directory="/home/infantresearch/tf219/tf219/lib/python3.12/site-packages/pycwt/sample"):
    cache_files = glob.glob(os.path.join(directory, "*.npy"))
    for f in cache_files:
        os.remove(f)
        print(f"Removed cache file: {f}")
        
def load_data_mat(keypoints_path):
# Loads the keypoints from the processed .mat files
# Output is a dictionary with the infant and parent keypoints with the 
# associated dyad number

    dyad_info = {}
    dyad_name = get_video_name(keypoints_path)
    dyad_number = get_dyad_number(dyad_name)
    dyad_info_mat = loadmat(keypoints_path)
    
    infant_keypoints_timeseries = np.array(dyad_info_mat["Infant"][DESIRED_JOINT_INDICES, :])
    parent_keypoints_timeseries = np.array(dyad_info_mat["Parent"][DESIRED_JOINT_INDICES, :])
    
    infant_info = {}
    parent_info = {}
    
    dyad_info["Dyad Number"] = dyad_number
    
    for (joint, index) in zip(DESIRED_JOINT_NAMES, range(len(DESIRED_JOINT_NAMES))):
        infant_info[joint] = infant_keypoints_timeseries[index, :]
        parent_info[joint] = parent_keypoints_timeseries[index, :]
        
    dyad_info["Infant"] = infant_info
    dyad_info["Parent"] = parent_info
    
    return dyad_info

def find_non_nan_segments(signal):
# Finds the non-NaN segments of a signal and returns a list of tuples
# Each tuple contains the start and end indices of a non-NaN segment
    
    # Find where the signal goes from non-NaN to NaN
    split_indices = np.where(np.diff(np.isnan(signal)))[0] + 1
    
    # Split the signal into segments based on the split indices
    segments = np.split(signal, split_indices)
    
    # Filter out subarrays that contain NaN values
    non_nan_segments = [segment for segment in segments if not np.isnan(segment).any()]
    
    return non_nan_segments

def find_and_filter_non_nan_segments(signal, dt):
    # Filter out non-NaN segments that are too short for wavelet analysis
    
    # Calculate the minimum number of frames needed for wavelet analysis based on the Morlet wavelet standard deviation and the sampling frequency
    fs = 1/dt
    total_frames = len(signal)
    s_max = total_frames/(3 * MORLET_STD) # in fourier time scale
    min_frames = (mother.f0 * fs)/s_max # in frequency domain
    
    filtered_segments = [segment for segment in find_non_nan_segments(signal) if len(segment) > min_frames]
    return filtered_segments

def preprocess_signal(signal: np.ndarray):
    """Difference, detrend, and standardize while retaining missing samples."""
    signal = np.asarray(signal, dtype=float)
    missing = ~np.isfinite(signal)
    if missing.any():
        signal = signal.copy()
        signal[missing] = np.nan
        # Repair isolated dropped frames before differencing, so one missing
        # position does not invalidate two adjacent movement samples.
        filled = interpolate_gaps(signal)
        for start, end in runs(missing):
            if end - start == 1:
                signal[start] = filled[start]
    signal = np.diff(signal)
    valid = np.isfinite(signal)
    if valid.sum() < 2:
        return np.full_like(signal, np.nan)
    # With gaps, fit the trend on the original sample grid.
    if valid.all():
        values = detrend(signal, type='linear')
    else:
        time = np.flatnonzero(valid)
        trend = np.polyfit(time, signal[valid], 1)
        values = signal[valid] - np.polyval(trend, time)
    values -= values.mean()
    std = values.std(ddof=1)
    signal[valid] = values / std if std > 0 else np.nan
    return signal
        
def compute_wtc(dyad_info, joint_name, s0, dt, dj=DJ, significance_level=SIGNIFICANCE_LEVEL):
# Calculates the continuous wavelet transform (CWT) for the infant and parent joint timeseries
# Uses CWT from infant and parent to calculate coherence (formula can be found in the Fujiwara paper)
    if isinstance(joint_name, list):
        if len(joint_name) == 2:
            infant_signal = preprocess_signal(dyad_info["Infant"][joint_name[0]])
            parent_signal = preprocess_signal(dyad_info["Parent"][joint_name[1]])
        else:
            raise Exception("Number of joint names exceed number of subjects for WTC.")
    else:
        infant_signal = preprocess_signal(dyad_info["Infant"][joint_name])
        parent_signal = preprocess_signal(dyad_info["Parent"][joint_name])
    
    if infant_signal.shape != parent_signal.shape or infant_signal.size < 2:
        raise ValueError("WTC requires equal-length movement signals with at least two samples")
    missing = ~np.isfinite(infant_signal) | ~np.isfinite(parent_signal)
    if not missing.any():
        return wavelet.wct(infant_signal, parent_signal, dt, dj, s0,
                           wavelet='morlet', significance_level=significance_level, mc_count=1)

    return _compute_gapped_wtc(infant_signal, parent_signal, missing, s0, dt, dj,
                               significance_level)


def _compute_gapped_wtc(x, y, missing, s0, dt, dj, significance_level):
    """Use two Gaussian standard deviations as the WTC window at each scale."""
    morlet = wavelet.Morlet()
    if s0 == -1:
        s0 = 2 * dt / morlet.flambda()
    n_scales = max(0, round(np.log2(x.size * dt / s0) / dj))
    scales = s0 * 2 ** (np.arange(n_scales + 1) * dj)
    frequencies = 1 / (morlet.flambda() * scales)
    coherence = np.full((len(scales), x.size), np.nan)
    phase = np.full_like(coherence, np.nan)
    coi = (morlet.flambda() * morlet.coi() * dt
           * (x.size / 2 - np.abs(np.arange(x.size) - (x.size - 1) / 2)))
    significance = np.full(len(scales), np.nan)
    observed_runs = runs(~missing)
    if observed_runs.size:
        start, stop = max(observed_runs, key=lambda bounds: bounds[1] - bounds[0])
        if stop - start >= 3 and x[start:stop].std() > 0 and y[start:stop].std() > 0:
            try:
                significance = wavelet.wct_significance(
                    wavelet.ar1(x[start:stop])[0], wavelet.ar1(y[start:stop])[0],
                    dt=dt, dj=dj, s0=s0, J=n_scales, wavelet=morlet,
                    significance_level=significance_level, mc_count=1,
                )
            except Warning:
                # PyCWT raises this if its AR(1) fit is indeterminate.
                pass

    gap_lengths = np.unique(np.diff(runs(missing), axis=1))
    # Scales that accept the same gaps can share a segmented transform.
    half_windows = np.maximum(1, scales / dt)
    gap_groups = np.searchsorted(gap_lengths, half_windows, side="right")
    for group in np.unique(gap_groups):
        rows = gap_groups == group
        max_gap = gap_lengths[group - 1] if group else 0
        for segment, block_x, block_y in paired_segments(x, y, max_gap):
            if len(block_x) < 3 or block_x.std() == 0 or block_y.std() == 0:
                continue
            # Short blocks can have zero power at the longest scales.
            with np.errstate(divide="ignore", invalid="ignore"):
                block_wtc, block_phase, _, _, _ = wavelet.wct(
                    block_x, block_y, dt, dj, s0, J=n_scales, sig=False, wavelet=morlet)
            valid = np.isfinite(block_wtc[rows])
            coherence[rows, segment] = np.where(valid, block_wtc[rows], np.nan)
            phase[rows, segment] = np.where(valid, block_phase[rows], np.nan)
    coi[~np.isfinite(coherence).any(axis=0)] = np.nan
    return coherence, phase, coi, frequencies, significance
    
def compute_cross_wt(dyad_info, joint_name, s0, dt, dj=DJ, significance_level=SIGNIFICANCE_LEVEL):
# Calculates the cross wavelet transform (XWT) between the infant and parent time series signals 
# based on their individual CWTs
# Establishes the raw covariance/power between the time series joint signals

    infant_signal = preprocess_signal(dyad_info["Infant"][joint_name])
    parent_signal = preprocess_signal(dyad_info["Parent"][joint_name])
    
    xwt, coi, freqs, sig = wavelet.xwt(infant_signal, parent_signal, dt, dj, s0, 
                            wavelet='morlet', significance_level=significance_level)
    return xwt, coi, freqs, sig

def plot_wtc_xwt(dyad_number, dyad_info, joint_name, dt, s0):
# One figure has 3 subplots: 
# (1) Original time series signals of infant and parent joint 
# (2) Results from cross wavelet transform (raw covariance)
# (3) Results from coherence (normalization of cross wavelet transform)

    # Get original signals 
    infant_signal = dyad_info["Infant"][joint_name]
    parent_signal = dyad_info["Parent"][joint_name]
    
    min_signal = min(infant_signal.min(), parent_signal.min())
    max_signal = max(infant_signal.max(), parent_signal.max())

    # Compute WCT and XWT before setting up figure w/ plots (clear cache to avoid using previous results)
    clear_pycwt_cache()
    wct, a_wct, wct_coi, wct_freq, sig = compute_wtc(dyad_info, joint_name, s0, dt)
    xwt, xwt_coi, xwt_freq, sig_xwt = compute_cross_wt(dyad_info, joint_name, s0, dt)
    
    # Initialize time/frequency scales
    max_frames = max(len(infant_signal), len(parent_signal))
    timestamps = np.arange(max_frames - 1) * dt
    original_timestamps = np.arange(max_frames) * dt
    
    wct_period = 1/wct_freq
    xwt_period = 1/xwt_freq
    
    # Set up figure and respective subplots
    fig, ax = plt.subplots(3, 1, figsize=(10, 12))
    fig.suptitle(f"Wavelet Analysis of {joint_name} from Dyad #{dyad_number}")
    
    # Subplot 1: Original position signals in image space
    ax[0].set_title("Original Signal")
    ax[0].set_xlabel("Time (s)")
    ax[0].set_ylabel("Position (px)")
    ax[0].set_ylim([min_signal - 100, max_signal + 100])
    ax[0].plot(original_timestamps, infant_signal, color='blue', label='Infant')
    ax[0].plot(original_timestamps, parent_signal, color='red', label='Parent')
    ax[0].legend(loc='upper right')
    
    # Subplot 2: Cross Wavelet Transform
    ax[1].set_title("Cross Wavelet Transform")
    ax[1].set_xlabel("Time (s)")
    ax[1].set_ylabel("Frequency (Hz)")
    ax[1].set_yscale('log', base=2)
    ax[1].set_yticks(FREQUENCY_TICKS)
    ax[1].get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax[1].set_ylim([xwt_freq.min(), xwt_freq.max()])
    # ax[1].invert_yaxis()
    
    im = ax[1].pcolormesh(timestamps, xwt_freq, np.abs(xwt), 
                    cmap='jet', norm=matplotlib.colors.LogNorm())
    ax[1].fill_between(timestamps, 1/wct_coi, xwt_freq.min(), alpha=0.5, 
                       color='gray', hatch='x', label='COI')
    xwt_sig_plot = sig_xwt[:, np.newaxis] * np.ones_like(xwt)
    ax[1].contour(timestamps, xwt_freq, xwt_sig_plot, levels=[1.0], colors='black', linewidths=1.5)
    fig.colorbar(im, ax=ax[1], label='Cross Wavelet Power')
    
    # Subplot 3: Wavelet Coherence
    ax[2].set_title("Cross Wavelet Coherence")
    ax[2].set_xlabel("Time (s)")
    ax[2].set_ylabel("Frequency (Hz)")
    ax[2].set_yscale('log', base=2)
    ax[2].set_yticks(FREQUENCY_TICKS)
    ax[2].get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax[2].set_ylim([wct_freq.min(), wct_freq.max()])
    # ax[2].invert_yaxis()
    
    im2 = ax[2].pcolormesh(timestamps, wct_freq, wct, 
                           cmap='jet', vmin=0, vmax=1)
    sig_clean = np.nan_to_num(sig, nan=0.0)
    wct_sig_plot = sig_clean[:, np.newaxis] * np.ones_like(wct)
    ax[2].fill_between(timestamps, 1/wct_coi, wct_freq.min(), alpha=0.5, 
                color='gray', hatch='x', label='COI')
    ax[2].contour(timestamps, wct_freq, wct/wct_sig_plot, levels=[1.0], 
                  colors='black', linewidths=1.5)

    # Create 2D grid for arrow quiver to show lead-lag relationships
    wct_sig_mask = wct > sig_clean[:, np.newaxis]
    
    
    t_grid, p_grid = np.meshgrid(timestamps[::PHASE_TIME_STEP], wct_freq[::PHASE_SCALE_STEP])
    u = np.cos(a_wct[::PHASE_SCALE_STEP, :: PHASE_TIME_STEP])
    v = np.sin(a_wct[::PHASE_SCALE_STEP, ::PHASE_TIME_STEP])
    mask = wct_sig_mask[::PHASE_SCALE_STEP, ::PHASE_TIME_STEP]
    
    ax[2].quiver(t_grid[mask], p_grid[mask], u[mask], v[mask], 
                 units='width', pivot='mid', headwidth=3, width=0.002, scale=50)
    
    fig.colorbar(im2, ax=ax[2], label='Coherence', extend='both')
    
    plt.tight_layout(pad=3.0)
    
    # Save figure to folder in same directory
    fig_name = IMAGES_DIR / f"dyad_25_wtc_{joint_name}.png"
    # plt.savefig(fig_name)
    
    plt.show()
    
def compute_cwt(dyad_info, joint_name, dt, dj=DJ):
    # Compute the wavelet transform for a given pair of time series signals, representing an infant-parent dyad 
    if isinstance(joint_name, list):
        if len(joint_name) == 2: # for unlike joint pairs (ie. arm and leg)
            infant_signal = preprocess_signal(dyad_info["Infant"][joint_name[0]])
            parent_signal = preprocess_signal(dyad_info["Parent"][joint_name[1]])
        else:
            raise Exception("Number of joint names exceed number of subjects for WTC.")
    else:
        infant_signal = preprocess_signal(dyad_info["Infant"][joint_name])
        parent_signal = preprocess_signal(dyad_info["Parent"][joint_name])
        
    dyad_cwt = {}
        
    dyad_signal = [infant_signal, parent_signal]
    labels = ["Infant", "Parent"]
    for (label, signal) in zip(labels, dyad_signal):
        dyad_cwt[label] = {}
        cwt, sj, freqs, coi, fft, fft_freqs = wavelet.cwt(signal, dt, dj)
        dyad_cwt[label]["CWT"] = cwt
        dyad_cwt[label]["Scale"] = sj
        dyad_cwt[label]["Freqs"] = freqs
        dyad_cwt[label]["COI"] = coi
        dyad_cwt[label]["FFT"] = fft
        dyad_cwt[label]["FFT_Freqs"] = fft_freqs
      
    return dyad_cwt

def main():
    
    # Initialize necessary info for wavelet analysis 
    dyad_info = load_data_mat(keypoints_dir)
    dyad_number = dyad_info["Dyad Number"]
    
    for joint_name in DESIRED_JOINT_NAMES:
        infant_signal = dyad_info["Infant"]["Right Elbow"]
        parent_signal = dyad_info["Parent"]["Left Elbow"]
                
        max_frames = max(len(infant_signal), len(parent_signal))
        dt = 1/(max_frames/VIDEO_DURATION_SECONDS) # assuming all videos are exactly 4 minutes long (not always true, but can be resolved in batch analyses later)
        s0 = MIN_SCALE_MULTIPLIER * dt

        # print(f"Computing WTC for {joint_name}....")
        # plot_wtc_xwt(dyad_number, dyad_info, joint_name, dt, s0)
if __name__ == "__main__":
    main()
    
    
    





