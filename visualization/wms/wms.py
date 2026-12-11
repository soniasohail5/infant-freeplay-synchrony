import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt

from visualization.wtc.single_dyad_wtc_analysis import (
    load_data_mat,
    compute_cwt,
)
from config.settings import NOMINAL_FPS
from visualization.settings import MOVEMENT_PATH
from visualization.wms.settings import MAX_FREQ, MIN_FREQ


def compute_wms(
    dyad_info,
    joint_name,
    fs,
    window_size=2.0,
    step_size=0.5,
    minfreq=MIN_FREQ,
    maxfreq=MAX_FREQ,
):
    """
    Calculate windowed multiscale synchrony using PyCWT.

    WMS = 1 - normalized Shannon entropy of relative phase.

    Parameters
    ----------
    dyad_info : dict
        Loaded infant-parent keypoint data.
    joint_name : str or list
        Joint name, or a pair of joint names.
    fs : float
        Sampling frequency in Hz.
    window_size : float
        Window duration in seconds.
    step_size : float
        Step between windows in seconds.
    minfreq, maxfreq : float
        Frequency range to analyze, in Hz.

    Returns
    -------
    results : dict
        WMS matrix, time points, frequencies, and supporting data.
    """

    if fs <= 0:
        raise ValueError("Sampling frequency must be positive.")

    if window_size <= 0 or step_size <= 0:
        raise ValueError("Window and step sizes must be positive.")

    dt = 1.0 / fs
    window_samples = round(window_size * fs)
    step_samples = round(step_size * fs)

    if window_samples < 2 or step_samples < 1:
        raise ValueError("Invalid window or step size.")

    # Compute CWT using the existing PyCWT implementation.
    dyad_wct = compute_cwt(dyad_info, joint_name, dt)

    wt_x = np.asarray(dyad_wct["Infant"]["CWT"])
    wt_y = np.asarray(dyad_wct["Parent"]["CWT"])

    frequencies = np.asarray(dyad_wct["Infant"]["Freqs"])
    coi_x = np.asarray(dyad_wct["Infant"]["COI"])
    coi_y = np.asarray(dyad_wct["Parent"]["COI"])

    # Expected PyCWT layout: (frequency, time).
    if wt_x.shape != wt_y.shape:
        raise ValueError("Infant and parent CWT shapes do not match.")

    if wt_x.ndim != 2:
        raise ValueError("CWT arrays must be two-dimensional.")

    if wt_x.shape[0] != len(frequencies):
        raise ValueError(
            "Frequency array does not match the CWT frequency dimension."
        )

    n_frequencies, n_samples = wt_x.shape

    if n_samples < window_samples:
        raise ValueError(
            f"Signal has {n_samples} samples, but each window requires "
            f"{window_samples} samples."
        )

    # Select frequencies within the desired range.
    if not (0 < minfreq < maxfreq < fs / 2):
        raise ValueError(
            "Require 0 < minfreq < maxfreq < Nyquist frequency."
        )

    freq_mask = (
        (frequencies >= minfreq)
        & (frequencies <= maxfreq)
    )

    if not np.any(freq_mask):
        raise ValueError(
            "No PyCWT frequencies fall within the requested range. "
            "Check the frequency range or CWT scale settings."
        )

    frequencies = frequencies[freq_mask]
    wt_x = wt_x[freq_mask, :]
    wt_y = wt_y[freq_mask, :]

    # Calculate circular relative phase.
    wt_theta = np.angle(wt_x * np.conj(wt_y))

    # PyCWT COI is usually in frequency units (Hz).
    # A frequency is outside the COI where f < 1 / COI.
    # COI values of zero are treated as outside the reliable region.
    coi_x = coi_x.squeeze()
    coi_y = coi_y.squeeze()

    if len(coi_x) != n_samples or len(coi_y) != n_samples:
        raise ValueError(
            "COI arrays must have one value per time sample."
        )

    # Le Van Quyen et al. heuristic.
    num_bins = max(
        2,
        int(np.floor(
            np.exp(0.626 + 0.4 * np.log(window_samples - 1))
        ))
    )

    # Sliding-window start indices.
    starts = np.arange(
        0,
        n_samples - window_samples + 1,
        step_samples
    )

    n_windows = len(starts)

    # Output matrices: (frequency, time window).
    wms = np.full((len(frequencies), n_windows), np.nan)
    phase_coherence = np.full_like(wms, np.nan)
    mean_relative_phase = np.full_like(wms, np.nan)

    # Frequency-specific COI mask.
    coi_mask = (
        (coi_x[np.newaxis, :] > 0)
        & (coi_y[np.newaxis, :] > 0)
        & (
            frequencies[:, np.newaxis]
            >= 1.0 / np.maximum(
                np.minimum(coi_x, coi_y)[np.newaxis, :],
                np.finfo(float).tiny
            )
        )
    )

    for wi, start in enumerate(starts):
        end = start + window_samples

        for fi in range(len(frequencies)):
            phase = wt_theta[fi, start:end]

            # Only retain samples inside the COI for both participants.
            valid = (
                coi_mask[fi, start:end]
                & np.isfinite(phase)
            )
            phase = phase[valid]

            # Avoid unreliable estimates from very small samples.
            if len(phase) < max(5, num_bins // 2):
                continue

            # Convert radians to [0, 1) for circular histogramming.
            phase_unit = np.mod(phase, 2 * np.pi) / (2 * np.pi)

            counts, _ = np.histogram(
                phase_unit,
                bins=num_bins,
                range=(0.0, 1.0)
            )

            probabilities = counts / counts.sum()

            # MATLAB-style phase concentration.
            entropy = stats.entropy(probabilities)

            wms[fi, wi] = (
                1.0 - entropy / np.log(num_bins)
            )

            # Magnitude-squared phase coherence.
            phase_coherence[fi, wi] = np.abs(
                np.mean(np.exp(1j * phase))
            ) ** 2

            # Circular mean relative phase in radians.
            mean_relative_phase[fi, wi] = np.angle(
                np.mean(np.exp(1j * phase))
            )

    # Center times of windows, in seconds.
    time_points = (
        starts + window_samples / 2
    ) / fs

    return {
        "WMS": wms,
        "phase_coherence": phase_coherence,
        "mean_relative_phase": mean_relative_phase,
        "time": time_points,
        "frequencies": frequencies,
    }


def plot_wms_heatmap(results, joint_name):
    """Plot frequency-by-time WMS as a heatmap."""

    times = results["time"]
    frequencies = results["frequencies"]
    wms = results["WMS"]

    if wms.size == 0 or len(times) == 0:
        raise ValueError("WMS output is empty.")

    fig, ax = plt.subplots(figsize=(12, 6))

    mesh = ax.pcolormesh(
        times,
        frequencies,
        wms,
        shading="auto",
        cmap="viridis",
        vmin=0,
        vmax=1,
    )

    fig.colorbar(
        mesh,
        ax=ax,
        label="WMS (normalized phase concentration)"
    )

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title(f"Windowed Multiscale Synchrony — {joint_name}")

    if np.all(frequencies > 0):
        ax.set_yscale("log")

    fig.tight_layout()
    plt.show()


def main():
    dyad_info = load_data_mat(MOVEMENT_PATH)

    joint_name = "Left Shoulder"

    # Set this to the actual sampling frequency of your data.
    fs = NOMINAL_FPS

    results = compute_wms(
        dyad_info=dyad_info,
        joint_name=joint_name,
        fs=fs,
    )

    print("WMS shape:", results["WMS"].shape)
    print("Frequency range:", results["frequencies"].min(),
          "to", results["frequencies"].max(), "Hz")
    print("WMS minimum:", np.nanmin(results["WMS"]))
    print("WMS maximum:", np.nanmax(results["WMS"]))

    plot_wms_heatmap(results, joint_name)


if __name__ == "__main__":
    main()
