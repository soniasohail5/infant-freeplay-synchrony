# Labelling and identity correction

Keep participant IDs consistent across frame detections and apply manually verified identity swaps. Start with MeTRABS frame JSON for automatic labelling or with extracted keypoint MAT files for logged corrections. Shared paths and defaults are in [preprocessing settings](../settings.py) and [configuration](../../config/README.md).

| Function or entry point | Inputs | Output | When to use |
| --- | --- | --- | --- |
| `movement_separation_batch.two_detection_labeling(current_dyad_info, previous_person_0, previous_person_1)` | Current-frame detections and the previous observations for the two tracked participants | Labelled frame detections | Maintain identity across frames with two detections |
| `movement_separation_batch.three_detection_labeling(current_dyad_info, previous_dyad_info)` | Current and previous frame detections | Labelled frame detections using assignment costs | Assign identities when a third detection is present |
| `python -m preprocessing.labelling.consistent_id_format` | Dyad ID entered at the prompt and the configured JSON folder | Frame JSON with standardized IDs | Normalize an experimental labelling export |
| `fix_mislabelling.find_all_swap_indices(swap_log_df, dyad_number)` / `swap_keypoints(data_1, data_2, indices_list)` | Swapping log and dyad ID, then paired series and frame indices | Frame-index groups and corrected copies of the series | Apply verified swap intervals |
| `fix_mislabelling.plot_interval(original_data, swapped_data, joint, coordinate, start, end, title)` | Original and corrected series and a frame interval | Plot of the corrected trajectory | Review a logged correction |
| `separation_accuracy.load_frames_from_json(folder)` | Labelled frame JSON folder | Frame detections for the identity consistency check | Investigate a labelling run before MAT export |

## Example workflow

1. Run `python -m preprocessing.labelling.movement_separation_batch` against the configured frame JSON directory.
2. Export labelled detections with `python -m preprocessing.mat_keypoints`. Check the [local swapping log](../../config/README.md) for known identity errors.
3. Set the target dyad in `fix_mislabelling.py` and run `python -m preprocessing.labelling.fix_mislabelling` when a manual correction is needed. Review the corrected trajectory and check the MAT schema before using it for [filtering and interpolation](../filtering_interpolation/README.md). The correction writer emits `Infant` and `Parent`, while the extraction loader expects `person_0_2d` and `person_1_2d`.

## Example figure

![Corrected infant head trajectory for dyad 40 around a logged swap interval](../../outputs/images/documentation/labelling-swap-review.png)

The blue line shows the corrected vertical position of the infant’s head in dyad 40 across frames 5115–5273. The review script plots only the corrected series and adds a 10-unit display offset. A break in the trace marks samples without a plotted value. Use the abrupt changes around frames 5190–5220 to identify frames to review against the video and the swap log.
