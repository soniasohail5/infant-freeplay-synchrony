# Keypoint preprocessing and data exploration

This folder turns video detections into participant-labeled keypoints, repairs known tracking and identity issues, and prepares one-dimensional movement signals for synchrony analysis. It also produces gap and interpolation reports. Batch scripts use configured data locations. Review their source and destination directories before running them on a new dataset.

Edit [settings.py](settings.py) for shared extraction, gap, interpolation, and reporting defaults. The proposed threshold marker in the gap histogram is configured separately from the applied interpolation cutoff.

- [Labelling](labelling/README.md) covers frame-to-frame identity assignment and manual swaps.
- [Filtering and interpolation](filtering_interpolation/README.md) covers trajectory cleanup, threshold reports, and processed movement exports.

## Detection, identity correction, and signal preparation

| Function or entry point | Inputs | Output | When to use |
| --- | --- | --- | --- |
| `python -m preprocessing.metrabs_video` | Configured video files, MeTRABS model, and skeleton settings | Frame-level keypoint JSON and annotated images in the configured destination | Extract detections from source video |
| `movement_separation_batch.two_detection_labeling` / `three_detection_labeling` | Current frame detections and previous-frame participant references | Current detections labeled with participant IDs | Maintain identities across frames |
| `python -m preprocessing.mat_keypoints` | Configured participant-labeled frame JSON folders | Extracted 2D MAT files with `person_0_2d`, `person_1_2d`, and `person_2_2d` arrays | Pack frame-level detections for downstream processing |
| `missing_gaps_stats.import_data(dyad_file_path)` | Extracted MAT file | `infant` and `parent` arrays indexed by joint, coordinate, and frame | Load participant-labeled coordinates |
| `fix_mislabelling.find_all_swap_indices(swap_log_df, dyad_number)` / `swap_keypoints(data_1, data_2, indices_list)` | Swap-log table and dyad ID, then two arrays and the selected frame indices | Logged frame-index groups, then corrected arrays | Repair identity swaps documented in the local log |
| `signal_postprocessing.replace_missing(data)` | Keypoint array with zeros marking missing detections | Float copy with zeros converted to NaN and a flag indicating whether it contains NaNs | Prepare raw keypoint values for gap detection |
| `signal_postprocessing.linear_interp(data, nan_index=None)` / `spline_interp(data)` | One-dimensional samples. Linear interpolation accepts optional target indices | Filled signal copy | Compare interpolation methods |
| `signal_postprocessing.lin_interp_threshold(data, threshold)` | One-dimensional signal and maximum gap length in frames | Signal with eligible gaps interpolated | Apply an explicit gap-length limit |
| `signal_postprocessing.butterworth_filter(data, order, cutoff, sample_freq)` | Signal, filter order, and cutoff and sampling rate in Hz | Low-pass filtered signal | Compare a frequency-based filter |
| `signal_postprocessing.movmad_filter(data, window)` / `movavg_filter(data, window)` | Signal and window length in samples | Median-filtered or moving-average signal | Compare smoothing methods |
| `full_preprocessing.normalize_signal(data_x, data_y)` | Paired x and y coordinate arrays | Euclidean magnitude at each sample | Build the scalar coordinate series used by the current pipeline |
| `python -m preprocessing.filtering_interpolation.full_preprocessing` | Configured extracted or identity-corrected 2D keypoints | Processed MAT files with `Infant` and `Parent` movement arrays | Prepare movement input for WTC and WMS |

## Gap and interpolation exploration

| Function or entry point | Inputs | Output | When to use |
| --- | --- | --- | --- |
| `signal_plotting.find_missing_segments_indices(data)` | One-dimensional signal with NaNs | Groups of consecutive missing indices | Measure gap lengths or find valid intervals |
| `missing_gaps_stats.detect_gap_clusters(start_frames, end_frames, threshold, video_duration_in_frames)` | Gap boundaries, clustering threshold, and recording length in frames | Cluster timing and counts | Inspect gaps that occur close together |
| `python -m preprocessing.missing_gaps_stats` | Configured extracted keypoint MAT files | Infant and parent gap sheets | Build the [data gap workbook](../outputs/data_gaps/README.md) |
| `data_loss_histogram.load_gap_data(excel_path, infant_sheet, parent_sheet)` | Gap workbook and two sheet names | Two DataFrames | Load gap records for cohort or dyad plots |
| `data_loss_histogram.plot_gap_histogram(infant_df, parent_df)` / `gap_profiling.plot_gap_distribution(gap_data_df, dyad_number, subject_label, gap_threshold_frames)` | Cohort gap tables or a subject table with a dyad ID and cutoff | Cohort histogram PNG or per-dyad plot | Check the distribution of missing runs |
| `interpolation_threshold.calculate_data_loss(head_signal, gap_threshold)` | One-dimensional head signal with NaNs and cutoff in frames | Frame counts, loss percentage, and recovery percentage | Evaluate one candidate threshold |
| `interpolation_threshold.sweep_gap_thresholds_for_dyad(infant_head_signal, parent_head_signal, gap_thresholds)` | Paired head signals and candidate thresholds | A per-threshold result list for each participant | Compare threshold choices before applying them |
| `python -m preprocessing.filtering_interpolation.interpolation_model` / `python -m preprocessing.filtering_interpolation.interpolation_threshold` | Configured keypoint MAT files and model or sweep settings | Per-dyad summary or head-threshold workbook | Produce [interpolation reports](../outputs/interpolation_model/README.md) |

## Example workflow

1. For a new recording, extract MeTRABS detections, apply identity labeling, and assemble the frame JSON into an extracted 2D MAT file. For an existing extracted MAT file, start with `import_data`.
2. Inspect gap statistics and compare interpolation thresholds. Apply the swapping log if the recording has verified identity errors.
3. Run `python -m preprocessing.filtering_interpolation.full_preprocessing` from the repository root after checking the configured input selection and output path.
4. Give the processed MAT file and the extracted MAT file to the [combined viewer](../visualization/README.md). Keep their sample grids aligned to the same source frames.

## Example figure

![Median head-keypoint data loss versus interpolation gap threshold for infants and parents](../outputs/images/documentation/head-data-loss.png)

The horizontal axis is the candidate maximum gap length in frames. The vertical axis is the median percentage of head-keypoint frames that would still be missing after interpolation. The blue infant curve falls as longer gaps become eligible, while the red parent median stays at zero over the plotted range. The dashed lines mark the 11-, 13-, and 20-frame candidates. A zero median can still coexist with substantial gaps in individual recordings.
