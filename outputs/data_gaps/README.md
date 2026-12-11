# Missing-data workbooks

This folder holds tracking-gap reports. The current master workbook has separate `Gap (Infant)` and `Gap (Parent)` sheets with rows for individual missing runs. The sheets identify the dyad and joint and record gap lengths and locations. Existing workbook versions can be retained for comparison.

| Producer or reader | Inputs | Output | When to use |
| --- | --- | --- | --- |
| `preprocessing.missing_gaps_stats.main()` | Extracted keypoint MAT files from the configured source folder | `3HYPER Joint Keypoint Missing Data Gap MasterFile 5.xlsx` | Generate an audit of tracking gaps |
| `preprocessing.data_loss_histogram.load_gap_data(excel_path, infant_sheet, parent_sheet)` | Workbook path and sheet names | Infant and parent DataFrames | Reuse an existing report |
| `preprocessing.data_loss_histogram.calculate_capture_percentage(gap_durations, threshold)` | Gap lengths and a cutoff in the same units | Percentage of gaps at or below the cutoff | Describe how many gaps fall within a candidate limit |
| `preprocessing.gap_profiling.plot_gap_distribution(gap_data_df, dyad_number, subject_label, gap_threshold_frames)` | One participant's gap table, dyad ID, label, and frame cutoff | Per-dyad plot | Inspect whether gaps cluster within a recording |

## Example workflow

Check the configured input folder before regenerating the workbook. The generator writes to the configured MasterFile 5 path.

```bash
python -m preprocessing.missing_gaps_stats
python -m preprocessing.data_loss_histogram
```

Open the gap sheets to find affected recordings and joints. Review the exported histogram in [images](../images/README.md), then use the [interpolation reports](../interpolation_model/README.md) to assess a candidate cutoff. Reading and writing the workbooks requires `openpyxl`.

## Example figure

![Histograms of recorded infant and parent tracking gaps with the proposed cutoff marked](../images/documentation/missing-gap-histogram.png)

The upper histogram counts missing head-keypoint runs for infants and the lower histogram does the same for parents. The horizontal axis is gap length in frames and each bar counts gaps of that length. The dashed line marks the proposed 10-frame cutoff, which covers 81.3% of infant gaps and 91.7% of parent gaps in MasterFile 5. The legend percentages use the full set of gaps, including those beyond the displayed range.
