# Filtering and interpolation

Prepare participant-labelled keypoints for synchrony analysis. This stage identifies missing samples, repairs eligible gaps, filters coordinates, and produces the scalar movement series. It also includes the scripts that compare gap thresholds and report data retention. Edit shared defaults in [preprocessing settings](../settings.py).

| Function or entry point | Inputs | Output | When to use |
| --- | --- | --- | --- |
| `signal_postprocessing.replace_missing(data)` | Keypoint samples with zeros marking missing detections | Float array with NaNs and a flag for missing values | Standardize missing samples before interpolation |
| `signal_postprocessing.lin_interp_threshold(data, threshold)` | One-dimensional signal and maximum gap length in frames | Signal with eligible gaps interpolated | Apply a chosen interpolation cutoff |
| `signal_postprocessing.movmad_filter(data, window)` / `butterworth_filter(data, order, cutoff, sample_freq)` | Signal and filter settings | Median-filtered or low-pass-filtered signal | Smooth keypoint trajectories or compare filters |
| `interpolation_threshold.sweep_gap_thresholds_for_dyad(infant_head_signal, parent_head_signal, gap_thresholds)` | Infant and parent head signals and candidate thresholds | Per-threshold loss and recovery results for both participants | Evaluate sensitivity to the gap cutoff |
| `python -m preprocessing.filtering_interpolation.interpolation_model` | Configured keypoint MAT files and gap threshold | Per-dyad [interpolation model workbook](../../outputs/interpolation_model/README.md) | Summarize retention under one threshold |
| `python -m preprocessing.filtering_interpolation.full_preprocessing` | Configured extracted or corrected 2D keypoint MAT files | Processed movement MAT files with `Infant` and `Parent` arrays | Prepare movement signals for the synchrony viewers |

## Example workflow

1. Use the MAT files from [labelling](../labelling/README.md). Run `python -m preprocessing.filtering_interpolation.interpolation_threshold` and `python -m preprocessing.filtering_interpolation.avg_data_loss_plotting` to compare gap cutoffs.
2. Review the report and confirm the cutoff in [settings.py](../settings.py). Check the source and destination directories configured for the preprocessing run.
3. Run `python -m preprocessing.filtering_interpolation.full_preprocessing`. Provide the processed MAT file and its matching extracted keypoints to the [combined viewer](../../visualization/README.md).

## Example figure

![Head-keypoint data loss versus the maximum interpolated gap for the project recordings](../../outputs/images/documentation/head-data-loss.png)

Threshold sweep summary generated from the project’s head-keypoint workbook.
