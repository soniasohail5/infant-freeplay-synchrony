# Pipeline outputs

This folder holds generated reports and figures. The report code lives in [preprocessing](../preprocessing/README.md) and [visualization](../visualization/README.md). Follow the subfolder guides for the input files and settings that produce each artifact.

| Producer or reader | Inputs | Output directory or artifact | When to use |
| --- | --- | --- | --- |
| `preprocessing.missing_gaps_stats.main()` | Configured extracted keypoint MAT files | [Data gaps](data_gaps/README.md) workbook | Audit tracking losses by dyad, subject, and joint |
| `preprocessing.filtering_interpolation.interpolation_model.main()` | Extracted keypoints and the configured interpolation model settings | [Interpolation model](interpolation_model/README.md) summary workbook | Review the effect of a chosen threshold across recordings |
| `preprocessing.filtering_interpolation.interpolation_threshold.main()` | Head signals and configured thresholds | [Interpolation model](interpolation_model/README.md) threshold workbook | Compare alternative gap limits |
| `preprocessing.data_loss_histogram.plot_gap_histogram(infant_df, parent_df)` | Infant and parent gap tables | [Images](images/README.md) histogram | Report the distribution of missing runs |
| `preprocessing.filtering_interpolation.avg_data_loss_plotting.plot_average_data_loss(infant_df, parent_df)` | Aggregated threshold tables | [Images](images/README.md) threshold curve | Inspect cohort-level sensitivity |
| `visualization.wtc.averaged_wtc_phase.main()` | Configured movement MAT files and WTC settings | [Images](images/README.md) coherence and phase figures | Inspect batch synchrony summaries |

## Example workflow

1. Generate the gap workbook for a configured set of extracted recordings.
2. Use the gap report to guide an interpolation threshold sweep. Review summary workbooks before committing to a preprocessing threshold for the dataset.
3. Generate gap and interpolation plots. Use the processed movement files for synchrony analysis, then save the selected figures alongside the quality-control figures in `images/`.

## Example figure

![Interpolation report comparing accepted gaps and preserved data across recordings](images/documentation/interpolation-model.png)

This report summarizes interpolation at the configured 12-frame cutoff. The upper row shows infant results and the lower row shows parent results. From left to right, the panels show counts of accepted and rejected gaps, the longest rejected gap in frames, the percentage of video preserved, and the percentage of preserved frames that were interpolated. Read the last two panels together to distinguish how much data was kept from how much of it was reconstructed.
