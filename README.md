# Quantifying Infant-Parent Movement Synchrony From Freeplay Using Human Pose Estimation & Wavelet Analysis

This project uses prerecorded free-play videos to study how infants and parents coordinate their movements. We track selected joints, turn their positions into movement signals, and compare the signals over time. The combined viewer lets you check the results against the original video.

## Pipeline

1. Use [MeTRAbs](https://github.com/isarandi/metrabs) to estimate joint locations in each video frame.
2. Track which detections belong to the infant and parent, correct known swaps, and export the 2D keypoints.
3. Fill short gaps and smooth the coordinates to create movement signals.
4. Calculate wavelet transform coherence (WTC) and windowed multiscale synchrony (WMS) for the selected joint pair.
5. Display the video, selected joint markers, and both heatmaps on the same timeline.

See the [pipeline diagram](outputs/images/documentation/pipeline-diagram.png) for the flow from video to figure.

## Dependencies

Use Python 3.12 in a virtual environment. To install libraries individually, use the package names below with pip, for example `python -m pip install numpy`.

| pip package | usage |
| --- | --- |
| `numpy` | Joint coordinates and movement signal calculations |
| `scipy` | Reading and writing MAT files, interpolation, and signal filtering |
| `matplotlib` | Plots, heatmaps, and interactive viewer controls |
| `opencv-python` | Reading video frames through the `cv2` module |
| `pycwt` | Wavelet transform coherence (WTC) |
| `pandas` | Preprocessing and tabular reports |
| `openpyxl` | Reading and writing Excel workbooks |
| `tensorflow` | Running the [MeTRAbs](https://github.com/isarandi/metrabs) pose estimation model |
| `tensorflow-hub` | Loading MeTRAbs for pose estimation and frame visualization |
| `setuptools<82` | Providing `pkg_resources` for the extraction scripts |

For the combined viewer and WTC/WMS analysis, install the first five packages together and use an interactive Matplotlib backend such as TkAgg or QtAgg.

```bash
python -m pip install numpy scipy matplotlib opencv-python pycwt
```

Install additional packages only for the steps you use.

- **Preprocessing and Excel reports** — `python -m pip install pandas openpyxl`
- **MeTRAbs pose estimation and frame visualization** — `python -m pip install tensorflow tensorflow-hub "setuptools<82"`

## Quick start

From the repository root, run:

```bash
python -m visualization.wtc_wms_video_visualization
```

The viewer opens dyad 25 when the configured lab files are available. Select an infant joint and a parent joint, then use the frame slider to compare both heatmaps with the video. The WMS selector switches between `matlab` and `corrected` modes.

For another recording, supply `--video` for the MP4, `--keypoints` for the extracted 2D keypoint MAT file, and `--movement` for the processed movement MAT file. Use `--first-keypoint-frame` if the MAT files start after video frame zero. Check the recording’s sampling rate before interpreting WMS frequencies because the viewer currently uses dyad 25’s rate for WMS.

## WTC and WMS

- **Wavelet transform coherence (WTC)** measures how strongly two signals are related at a particular time and frequency. In this project, high WTC means the infant’s and parent’s selected joint signals share a consistent pattern at that movement rhythm. [Grinsted, Moore, and Jevrejeva (2004)](https://npg.copernicus.org/articles/11/561/2004/)
- **Windowed multiscale synchrony (WMS)** measures how concentrated the phase differences between two signals are within a sliding time window at each frequency. High WMS means the relative timing is consistent, as when the parent repeatedly moves slightly after the infant. [Likens and Wiltshire (2021)](https://academic.oup.com/scan/article/16/1-2/232/5912972) · [Aaron Likens’ MATLAB WMS repository](https://github.com/aaronlikens/wms)

### WMS modes

Both modes measure how concentrated the phase difference between the infant and parent signals is within each time window. They differ in how they group the phase angles before calculating SI.

- **`matlab`** follows the released MATLAB code. It wraps angles every 1 radian and creates one fewer histogram bin than it uses to normalize the score. Use this mode to reproduce the MATLAB-style calculation. It is the viewer default.
- **`corrected`** wraps angles over a full 2π-radian cycle and uses the same number of bins for the histogram and score normalization. Use this mode when the analysis should preserve phase differences across the full circle. It is the offline WMS command default.

The two modes can produce different scores for the same movement signals. Record which mode you used and keep it consistent when comparing recordings.

## Where to find things

| Folder | What it contains |
| --- | --- |
| [`config/`](config/README.md) | Recording catalog, joint definitions, and data paths |
| [`preprocessing/`](preprocessing/README.md) | Keypoint extraction, labelling, gap filling, and filtering |
| [`visualization/`](visualization/README.md) | WTC, WMS, and the combined viewer |
| [`outputs/`](outputs/README.md) | Gap reports, interpolation summaries, and figures |

## What’s next

Confirm the eligible recordings and their frame timing, verify the tracking and interpolation results, then compare real dyads with chance baselines. Use those checks to develop and validate rules for identifying when coordination breaks down and returns.

The [project documentation](PROJECT_DOCUMENTATION.md) has the dated accomplishments, current methodology, and handoff details.
