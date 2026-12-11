# Windowed multiscale synchrony

WMS measures how concentrated the relative wavelet phase is within a sliding window. The video viewers use `wms_matlab.py`, which advances one sample at a time and reports each window at its right endpoint. Gaps longer than half the analysis window split the calculation. Windows crossing a split are blank. Shorter gaps are interpolated within the retained segment.

Edit [settings.py](settings.py) for shared WMS frequency and wavelet defaults. The viewer and offline CLI have separate defaults for histogram mode and frequency count.

| Function or entry point | Inputs | Output | When to use |
| --- | --- | --- | --- |
| `wms_matlab.compute_wms(x, y, fs=30.0, **kwargs)` / `compute_wms_from_signals(...)` | Equal-length 1D movement series and sampling rate in Hz. Options include `window_seconds`, `minfreq`, `maxfreq`, `nfreqs`, `loglinear`, `mincycle`, `maxcycle`, `wavelet_length`, `mode`, and `compute_median` | WMS, phase coherence, circular mean phase, optional median phase, endpoint times, frequencies, CWT arrays, relative phase, and bin count | Calculate the same WMS estimator used by the video viewers |
| `wms_matlab.plot_wms_heatmap(results, joint_name="Left Shoulder")` | WMS result and plot label | Matplotlib figure | Inspect or export an offline WMS map |
| `wms_matlab.compare_to_matlab(mat, results)` | MATLAB reference dictionary and Python result | Printed shape or numerical error comparisons for common fields | Check agreement with reference arrays |
| `wms.compute_wms(dyad_info, joint_name, fs, window_size=2.0, step_size=0.5, minfreq=0.5, maxfreq=2.0)` | Loaded dyad, pair, sample rate, window and step in seconds, and frequency band | WMS, phase statistics, center times, and frequencies | Explore the separate PyCWT-based estimator with complete inputs |
| `wms_video_visualization.VideoWMSViewer(video_path, movement_path, keypoints_path, first_keypoint_frame=0)` | MP4, processed movement MAT, extracted 2D MAT, and optional zero-based start frame | Standalone interactive WMS figure | Review one metric against the video |
| `python -m visualization.wms.wms_matlab --matlab INPUT.mat` | MAT with arrays named `x` and `y`, plus optional `--fs`, `--mode`, and `--save` | Result MAT file, with an optional plot | Process a pair offline |

## Example workflow

From the repository root, run the estimator on a MAT file with two already prepared sampling-aligned movement series. Use their actual sampling rate.

```bash
python -m visualization.wms.wms_matlab --matlab path/to/pair.mat \
  --fs 27.49 --mode matlab --save outputs/pair_wms_matlab.mat
```

Use `--mode corrected` for a full-circle phase histogram with the requested number of bins. The `matlab` mode reproduces the released function's modulo-1 phase folding and bin-edge convention. In the [combined viewer](../README.md), select either mode to compare the same joint pair at a shared video frame.

## Example figure

![Corrected-mode WMS heatmap for dyad 25, infant neck and parent right elbow](../../outputs/images/documentation/wms-heatmap.png)

This corrected-mode plot uses the infant neck and parent right elbow signals from dyad 25. Each column summarizes relative-phase concentration over roughly four seconds and is plotted at the window’s right endpoint. The vertical axis spans 0.5–2 Hz, and brighter colors indicate more concentrated relative phase at that frequency. For example, the bright patch near 40 seconds and about 1.3 Hz identifies a window where the phase relationship was relatively consistent. The index by itself gives neither the direction of the phase offset nor a significance test.
