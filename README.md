# infant-freeplay-synchrony
Dataset and code for (1) preprocessing joint keypoint data extracted from MeTRABS and (2) developing models to quantify movement synchrony in infant-parent dyads

## Repository layout

| Directory | Contents |
| --- | --- |
| `config/` | Video catalog, dyad file selection, and the local keypoint swapping log |
| `preprocessing/` | Keypoint extraction and cleanup, filtering, interpolation, and data exploration |
| `visualization/` | Video and signal viewers, the combined WTC/WMS viewer, and shared NaN handling |
| `visualization/wtc/` and `visualization/wms/` | Metric-specific calculations, plots, and viewers |
| `outputs/data_gaps/` | Missing-data workbooks |
| `outputs/interpolation_model/` | Interpolation results and summaries |
| `outputs/images/` | Generated figures |

Run scripts as modules from the repository root.

```bash
python -m visualization.wtc_wms_video_visualization
python -m visualization.wtc.wtc_video_visualization
python -m visualization.wms.wms_video_visualization
```

The combined viewer accepts `--video`, `--movement`, and `--keypoints` for other
recordings. Use `--first-keypoint-frame` if the first keypoint sample starts
after frame zero. The swapping log and local missing-data workbooks are ignored
by Git. Place them in the respective directories when setting up a fresh checkout.
The Excel reporting scripts require `openpyxl`.
