# Generated figures

This folder collects quality-control plots and synchrony summaries for reviewing preprocessing choices and documenting analysis results.

| Producer | Inputs | Output | When to use |
| --- | --- | --- | --- |
| `preprocessing.data_loss_histogram.plot_gap_histogram(infant_df, parent_df)` | Infant and parent DataFrames from a gap workbook | `gap_duration_histogram.png` | Review typical and extreme tracking gaps |
| `preprocessing.filtering_interpolation.avg_data_loss_plotting.plot_average_data_loss(infant_df, parent_df)` | Aggregated infant and parent threshold results | `median_data_loss_curve_head.png` | Compare loss across candidate thresholds |
| `preprocessing.filtering_interpolation.plot_interpolation_model.plot_interpolation_model(infant_df, parent_df)` | Per-dyad interpolation summary tables | Displayed model summary figure. Saving to `interpolation_model_per_video.png` is optional | Compare model performance across recordings |
| `visualization.wtc.averaged_wtc_phase.plot_average_metric(..., save_name, qt_label, ...)` | Windowed averages, timing parameters, joint labels and pairs, destination, and metric label | Saved coherence or phase plot | Compare WTC or phase patterns across joint pairs |
| `visualization.wtc.averaged_wtc_phase.plot_phase_binned(head_phase_binned, shoulder_phase_binned, elbow_phase_binned, phase_labels)` | Phase-bin counts and bin labels | Head, shoulder, and elbow phase-count PNGs | Compare the distribution of relative phase |
| `visualization.wms.wms_matlab.plot_wms_heatmap(results, joint_name)` | Offline WMS result and joint label | Matplotlib figure. Call `fig.savefig(path)` to export it | Save a WMS view without the interactive controls |

## Example workflow

1. Run `python -m preprocessing.data_loss_histogram` and `python -m preprocessing.filtering_interpolation.avg_data_loss_plotting` after the corresponding workbooks exist.
2. From an offline WMS calculation, save `plot_wms_heatmap(results, "Neck / Right Elbow")` with `fig.savefig("outputs/images/dyad25_wms_neck_right_elbow.png")`.
3. Keep the dyad, joint pair, estimator mode, and window settings with any figure used to compare synchrony.

## Example figure

![Saved WMS heatmap from the processed dyad 25 movement signals](documentation/wms-heatmap.png)

This PNG exports the full corrected-mode WMS heatmap for the infant neck and parent right elbow in dyad 25. The horizontal axis is the right endpoint of each analysis window in seconds, and the vertical axis is frequency in Hz on a logarithmic scale. Yellow indicates a more concentrated relative-phase distribution and purple indicates a less concentrated one. The plot can be used to find intervals to inspect in the synchronized viewer.
