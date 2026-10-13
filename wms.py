import os
import math
import scipy.signal as sig
import scipy.stats as stats
import numpy as np
import matplotlib.pyplot as plt
from missing_gaps_stats import get_video_name, get_dyad_number
from single_dyad_wtc_analysis import load_data_mat, compute_wct

'''
Calculates the windowed multiscale synchrony (WMS) for a given pair of time-series signals (ie. infant and parent motion)
and plots it as a time-frequency heatmap. 

WMS Calculation
- Compute the continuous wavelet transform (CWT) of each signal using the Morlet wavelet
- Compute instantaneous phase of each signal using the Hilbert transform
- Compute the instantaneous relative phase difference
- Create a histogram of the relative phase differences over a sliding window (window size to be specified) (use np.histogram w/ density=True to get the probablities)
- Compute the probablities of each bin in the histogram
- Compute the Shannon entropy of the histogram to quantify the degree of synchrony (scipy.stats.entropy)
- Normalize the entropy values to a scale of 0 to 1 by dividing entropy by ln(max # of bins)

0 indicates perfect synchrony and 1 indicates complete asynchrony
'''

def compute_wms(dyad_info, joint_name, fs, window_size, step_size):

    """
    Computes the windowed multiscale synchrony (WMS) between two signals.

    Parameters:
    signal1 (np.ndarray): First time-series signal (e.g., infant motion).
    signal2 (np.ndarray): Second time-series signal (e.g., parent motion).
    fs (float): Sampling frequency of the signals.
    window_size (float): Size of the sliding window in seconds.
    step_size (float): Step size for sliding the window in seconds.

    Returns:
    np.ndarray: Array of WMS values for each window.
    np.ndarray: Array of time points corresponding to the center of each window.
    """
    dt = 1/fs  # time step based on sampling frequency
    
    # Calculate the number of samples per window and step
    window_samples = int(window_size * fs)
    step_samples = int(step_size * fs)
        
    # Calculate number of bins using the recommendation by Le Van Quyen et al. (2001)
    num_bins = math.exp(0.626 + 0.4 * math.log((window_size * fs) - 1))
    
    # Initialize arrays to hold WMS values and time points
    wms_values = []
    time_points = []
    
    # Loop through the signals with a sliding window
    for start in range(0, len(signal1) - window_samples + 1, step_samples):
        end = start + window_samples
        
        # Extract the current window from both signals
        window_signal1 = signal1[start:end]
        window_signal2 = signal2[start:end]
        
        # Compute the continuous wavelet transform (CWT) for both signals
        cwt_signal1, _ = compute_wct(window_signal1, )
        cwt_signal2, _ = compute_wct(window_signal2, )
        
        # Compute instantaneous phase using Hilbert transform
        phase_signal1 = np.angle(sig.hilbert(cwt_signal1))
        phase_signal2 = np.angle(sig.hilbert(cwt_signal2))
        
        # Compute relative phase difference
        relative_phase_diff = np.unwrap(phase_signal1 - phase_signal2)
        
        # Create histogram of relative phase differences
        hist, bin_edges = np.histogram(relative_phase_diff, bins=num_bins, density=True)
        
        # Compute Shannon entropy
        entropy_value = stats.entropy(hist)  
        
        # Normalize entropy to scale of 0 to 1
        normalized_entropy = entropy_value / np.log(num_bins)
        
        # Append the normalized entropy to the list of WMS values
        wms_values.append(normalized_entropy)
