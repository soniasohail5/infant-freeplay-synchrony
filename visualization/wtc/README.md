# Wavelet transform coherence

WTC estimates local coherence by smoothing wavelet spectra over time and scale. The time smoothing depends on frequency. The calculation uses a Morlet wavelet and keeps the timeline intact when signals contain gaps. For the gap cutoff, the implementation defines the effective WTC window as two Gaussian standard deviations of the time smoothing. A gap longer than half that window splits the calculation at the corresponding scale.

Edit [settings.py](settings.py) for shared WTC scale, significance, frequency-tick, and phase-arrow defaults.

| Function or entry point | Inputs | Output | When to use |
| --- | --- | --- | --- |
| `single_dyad_wtc_analysis.load_data_mat(keypoints_path)` | Processed MAT with `Infant` and `Parent` arrays | Dyad ID and per-person dictionaries keyed by joint name | Load movement data for WTC or the video viewers |
| `single_dyad_wtc_analysis.preprocess_signal(signal)` | One-dimensional movement series | First differences, detrended and standardized. Isolated nonfinite drops are repaired before differencing | Prepare a movement series for wavelet analysis |
| `single_dyad_wtc_analysis.compute_wtc(dyad_info, joint_name, s0, dt, dj=1/12, significance_level=0.95)` | Loaded dyad, one joint or `[infant_joint, parent_joint]`, smallest scale, seconds per sample, scale step, significance level | Coherence, relative phase, cone of influence, frequencies, and significance thresholds | Compute WTC for a selected pair with or without missing segments |
| `single_dyad_wtc_analysis.compute_cross_wt(dyad_info, joint_name, s0, dt, dj=1/12, significance_level=0.95)` | Dyad, pair, and wavelet settings | Cross-wavelet transform, cone of influence, frequencies, and significance thresholds | Examine shared wavelet power for complete inputs |
| `single_dyad_wtc_analysis.compute_cwt(dyad_info, joint_name, dt, dj=1/12)` | Dyad, pair, sample interval, and scale-step argument | Per-person coefficients, scales, frequencies, cone of influence, and FFT data | Inspect individual transforms for complete inputs |
| `averaged_wtc_phase.make_sliding_windows(data, window_size_frames, overlap)` | Time-series array, window length, and overlap in frames | Array of overlapping windows | Summarize WTC or phase across predefined intervals |
| `python -m visualization.wtc.averaged_wtc_phase` | Configured processed files, joint pairs, and analysis settings | Averaged coherence and phase plots in `outputs/images/` | Produce batch summaries |
| `python -m visualization.wtc.wtc_video_visualization` | Video, movement MAT, extracted MAT, and frame settings configured in the module | Standalone video/WTC figure | Inspect one recording with only WTC visible |

## Example workflow

Load a processed recording and compute coherence for the infant neck and parent right elbow. Use the processed signal's sampling rate. The example rate is the configured value for dyad 25.

```python
from visualization.wtc.single_dyad_wtc_analysis import compute_wtc, load_data_mat

dyad = load_data_mat("path/to/3HYPER.025 FREEPLAY DV PROCESSED 2D Keypoints.mat")
dt = 1 / 27.49
coherence, phase, coi, frequencies, significance = compute_wtc(
    dyad, ["Neck", "Right Elbow"], s0=2 * dt, dt=dt
)
```

Use the [combined viewer](../README.md) to inspect the same joint pair against the original movement and the WMS result.

## Example figure

![Dyad 25 head signals, cross-wavelet power, and wavelet coherence](../../outputs/images/documentation/wtc-heatmap.png)

The top panel shows the processed head-position series for the infant and parent in dyad 25. The middle panel shows cross-wavelet power, which tracks shared power across time and frequency. The bottom panel shows normalized wavelet coherence on a 0–1 scale. Black contours mark the WTC significance threshold, and arrows show relative phase where plotted. The hatched region marks the cone-of-influence boundary’s edge-affected side, where recording boundaries make the wavelet estimates less reliable.
