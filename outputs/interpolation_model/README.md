# Interpolation model reports

This folder holds workbooks describing how much tracking data an interpolation threshold recovers or leaves missing. The model summary evaluates the configured threshold across recordings. The head threshold workbook compares several candidate thresholds.

| Producer or reader | Inputs | Output | When to use |
| --- | --- | --- | --- |
| `preprocessing.filtering_interpolation.interpolation_model.main()` | Configured extracted 2D keypoint files and model settings | `interpolation_model_summary.xlsx`, with `Infant` and `Parent` sheets | Review accepted and rejected gaps and retained data per recording |
| `preprocessing.filtering_interpolation.interpolation_threshold.main()` | Configured head signals and threshold grid | `interpolation_data_loss_head.xlsx`, with per-dyad and aggregated sheets for each participant | Assess sensitivity to gap size |
| `preprocessing.filtering_interpolation.interpolation_threshold.save_results_to_excel(results_df, aggregated_df, output_path)` | Per-dyad and aggregate tables plus target path | Threshold workbook | Export a custom sweep |
| `preprocessing.filtering_interpolation.plot_interpolation_model.load_summary_data(excel_path)` | Summary workbook path | Infant and parent summary DataFrames | Make per-recording comparisons |
| `preprocessing.filtering_interpolation.avg_data_loss_plotting.load_aggregated_summary(excel_path)` | Head-threshold workbook path | Infant and parent aggregate DataFrames | Compare threshold curves across participants |

## Example workflow

```bash
python -m preprocessing.filtering_interpolation.interpolation_threshold
python -m preprocessing.filtering_interpolation.avg_data_loss_plotting
python -m preprocessing.filtering_interpolation.interpolation_model
python -m preprocessing.filtering_interpolation.plot_interpolation_model
```

Review the head-threshold curve in [images](../images/README.md) and inspect the summary plot for individual recordings with substantial remaining gaps. The summary plot is displayed by default. The scripts use separate configured thresholds, so record the chosen value in the model and preprocessing settings before generating final movement files. Workbook operations require `openpyxl`.

## Example figure

![Per-dyad summary showing accepted and rejected gaps, largest rejected gaps, and retained data](../images/documentation/interpolation-model.png)

The figure reads from `interpolation_model_summary.xlsx` and includes dyads with at least one rejected gap. Blue and red segments in the first column count accepted and rejected gaps. The next column shows each dyad’s longest rejected gap against the 12-frame reference. The green bars show retained duration, with labels in minutes and seconds, and the final blue bars show the share of retained frames that were interpolated. The horizontal bar panels sort their own rows, so match records by dyad ID when comparing columns.
