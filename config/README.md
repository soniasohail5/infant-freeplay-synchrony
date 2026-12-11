# Configuration and data selection

Use this folder to look up a dyad's source video and extracted keypoint files. The [video catalog](video_info.json) records dyad IDs, video basenames, frame rates in Hz, and keypoint basenames where available. The local label-swapping CSV supplies manual corrections to [fix_mislabelling.py](../preprocessing/labelling/fix_mislabelling.py).

Shared filesystem locations live in [paths.py](paths.py). Study assumptions and the joint map live in [settings.py](settings.py).

| Function or resource | Inputs | Output | When to use |
| --- | --- | --- | --- |
| `data_selector.get_video_file_path(dyad_number, folder_path)` | Dyad ID and directory containing MP4s | Path string for the cataloged video | Locate a recording by dyad ID |
| `data_selector.get_mat_file_path(dyad_number, folder_path)` | Dyad ID and directory containing MAT files. The function prompts for `2D` or `3D` | Path string for the requested keypoint export | Locate extracted keypoints for a recording |
| `paths.CONFIG_DIR`, `OUTPUTS_DIR`, `DATA_GAPS_DIR`, `INTERPOLATION_MODEL_DIR`, `IMAGES_DIR` | Repository layout | Absolute `Path` constants | Read or write repository files independently of the working directory |
| `3HYPER Joint Keypoint Label Swapping Log.csv` | Locally maintained correction log | Dyad-specific swap instructions | Correct verified identity swaps during preprocessing |

## Example workflow

1. Find dyad 25 in `video_info.json` and confirm the video name, frame rate, and 2D keypoint basename.
2. Resolve the recording and extracted keypoints with the functions above. For example, call `get_mat_file_path(25, keypoint_directory)` and enter `2D` at the prompt.
3. Pass the extracted MAT file to [preprocessing](../preprocessing/README.md) or use it as `--keypoints` in the [combined viewer](../visualization/README.md). The viewer also needs the separate processed movement MAT file.

## Example figure

![Standalone WMS viewer opened with dyad 25 video and keypoints resolved through the catalog](../outputs/images/documentation/catalog-selected-viewer.png)

The standalone WMS viewer opened dyad 25 using the MP4 and extracted keypoint paths returned by the catalog selectors. The red marker identifies the selected infant joint and the blue marker identifies the selected parent joint. The frame slider sets the video time shown by the cursor in the heatmap below. This is an end-to-end example of using the catalog to load a matching recording and keypoint export.
