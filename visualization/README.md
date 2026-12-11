# Synchronized video and analysis

This folder combines the source video, extracted keypoints, and synchrony results on one timeline. The combined viewer shows WTC and WMS side by side and uses one joint selection and one playback state. The [WTC](wtc/README.md) and [WMS](wms/README.md) folders cover the individual estimators.

Edit [settings.py](settings.py) for shared recording paths, initial joints, keypoint alignment, and skeleton viewer settings.

| Function or entry point | Inputs | Output | When to use |
| --- | --- | --- | --- |
| `VideoWTCWMSViewer(video_path, movement_path, keypoints_path, first_keypoint_frame=0)` | MP4, processed movement MAT, extracted 2D keypoints MAT, and optional zero-based start frame | Interactive Matplotlib figure with shared selectors, playback, and WMS mode control | Compare WTC and WMS for the same pair and video frame |
| `VideoWTCWMSViewer.update(frame)` | Zero-based video frame | Refreshes video, markers, cursors, and revealed heatmap values | Seek programmatically |
| `signal_visualization.SkeletalVisualizer(raw_data, filtered_data, fs=30, title=..., video_path=None)` | Raw and filtered arrays for one person, sample rate, optional title and video | Single-person comparison viewer | Check how preprocessing changes a trajectory |
| `signal_visualization_multi.MultiPersonSkeletalVisualizer(persons_raw, persons_filtered, person_labels, fs=30, title=..., video_path=None)` | Per-person raw and filtered arrays, labels, sample rate, optional title and video | Multi-person skeletal comparison viewer | Inspect tracking or filtering across participants |
| `signal_visualization_multi.VideoLoader(video_path).get_frame(frame_idx)` | Video path and frame index | RGB frame array or `None` if unavailable | Inspect one frame or supply a background for an overlay |
| `synchrony_gaps.runs(mask)` | One-dimensional Boolean mask | Half-open start and end indices of consecutive true runs | Identify missing runs while retaining sample indices |
| `synchrony_gaps.interpolate_gaps(signal)` | One-dimensional signal with nonfinite samples | Filled copy using linear interpolation and the nearest observed value at edges. A wholly missing input remains missing | Fill gaps within an accepted analysis segment |
| `synchrony_gaps.paired_segments(x, y, max_gap)` | Paired equal-length signals and maximum bridgeable gap in samples | Iterator of original index slices and filled signals within each slice | Split at long gaps in either participant without moving later samples |

## Example workflow

Run from the repository root. The default files are configured for dyad 25.

```bash
python -m visualization.wtc_wms_video_visualization
```

For another recording, pass `--video`, `--movement`, and `--keypoints`. Set `--first-keypoint-frame` if the first sample in both MAT files starts after video frame zero. Choose the infant and parent joints, seek to a movement bout, then compare the heatmaps using the shared cursor. Switch **WMS mode** to compare the two histogram estimators at the same frame. Blank cells can indicate unrevealed or unavailable estimates, including long tracking gaps.

## Example figure

![Dyad 25 recording in the combined viewer with WTC, WMS, joint selectors, and playback controls](../outputs/images/documentation/combined-viewer.png)

Dyad 25 is paused at frame 2310, about 84 seconds into the video. The selected infant neck and parent right elbow are marked in red and blue. The bottom-left heatmap shows WTC, and the bottom-right heatmap shows WMS in `matlab` mode. Both cursors track the frame slider. WTC uses a frequency-dependent neighborhood around that time, while WMS places its estimate at the right endpoint of the analysis window. The blank area to the right of each cursor has yet to be revealed by playback.
