# 3HYPER infant–parent movement synchrony

**Project overview |Last Updated: December 11 2026**

The goal is to understand how infants and parents coordinate their movements while playing together. We use video to track selected joints, then look for periods when the infant’s and parent’s movements follow a consistent pattern. For example, the infant might reach while the parent moves a toy, or one person might turn their head shortly after the other.

The project has a working pipeline for extracting and cleaning joint movement signals and a viewer that shows two synchrony measures alongside the video. Dyad 25 is the demonstration recording. The next step is to check that the pipeline works across eligible recordings and determine whether the patterns it finds are stronger than we would expect by chance.

## Completed

- **Fall 2024** — Tested OpenPose on free-play videos and generated joint keypoints and skeleton overlays. Identified missed infant detections, blocked joints, and objects that the software mistook for people.
- **Spring 2025** — Exported upper-body keypoints and tested ways to distinguish the infant from the parent and find frames where their labels were swapped.
- **Summer 2025** — Switched to MeTRAbs for pose estimation and generated joint movement signals for both participants.
- **Fall 2025** — Expanded the tracked dataset from 54 to 68 dyads and added an assignment method for frames with three or more detections.
- **February 2026** — Compared median and Butterworth filtering and reviewed linear and cubic spline interpolation against the video.
- **March–April 2026** — Tested gap cutoffs from 5 to 30 frames, selected 12 frames for linear interpolation, and flagged recordings with long gaps or identity swaps.
- **May 2026** — Implemented wavelet transform coherence (WTC) for individual dyads and switched the input from position to frame-to-frame change in position magnitude.
- **June–July 2026** — Compared high and low coherence regions with dyad 25’s video. Built a WTC viewer and added the ability to compare different joints across participants.
- **July 2026** — Added exploratory summaries of coherence and phase across frequency bands and time windows.
- **September–December 2026** — Implemented windowed multiscale synchrony (WMS) with two ways to calculate phase concentration.
- **December 2026** — Added missing-data handling to both measures and combined the video and heatmaps in one viewer with shared joint and playback controls.

## Quick Start

Run the combined viewer from the repository root. It uses dyad 25 and the configured lab data paths by default.

```bash
python -m visualization.wtc_wms_video_visualization
```

The video is at the top, with WTC on the bottom left and WMS on the bottom right. Select one infant joint and one parent joint, then move the frame slider to see how both measures change during the same interaction. Start with a pair such as the infant neck and parent right elbow. Try the same joint on both participants, then compare different joints when they use different body parts during an interaction.

The viewer needs an MP4, an extracted 2D keypoint MAT file for the markers, and a processed movement MAT file for the heatmaps. For another recording, use `--video`, `--keypoints`, and `--movement`. If the first sample in both MAT files starts after the first video frame, pass its zero-based frame number with `--first-keypoint-frame`. The configured dyad 25 export starts at frame 1. Confirm the recording’s sampling rate before comparing frequency bands. The viewer uses the video FPS for WTC and still uses 27.49 Hz for WMS when alternate files are supplied.

| Folder | What to look for |
| --- | --- |
| `config/` | Recording catalog, joint definitions, and data paths |
| `preprocessing/labelling/` | Participant tracking, manual swap correction, and identity checks |
| `preprocessing/filtering_interpolation/` | Gap filling, filtering, movement export, and cutoff comparisons |
| `visualization/wtc/` and `visualization/wms/` | Metric calculations and individual viewers |
| `visualization/` | Combined viewer and shared missing-data handling |
| `outputs/` | Gap reports, interpolation summaries, and saved figures |

## How the pipeline works

![Process diagram from prerecorded free-play video to the synchronized WTC and WMS viewer](outputs/images/documentation/pipeline-diagram.png)

The viewer combines three inputs from the pipeline. It plays the original video, uses the extracted 2D keypoints for the joint markers, and displays WTC and WMS calculated from the processed movement signals.

1. **Extract joint locations.** MeTRAbs estimates joint locations for each detected person in each frame. The analysis uses the 2D image coordinates. Small body size, objects in the scene, and one participant blocking the other can all lead to missing or incorrect detections. The first version of the project used OpenPose. [Sárándi et al., MeTRAbs](https://arxiv.org/abs/2007.07227) · [Cao et al., OpenPose](https://arxiv.org/abs/1812.08008)
2. **Keep the infant and parent labels consistent.** Track the same two participants across frames and review sections where the labels appear to switch. The tracking code uses changes in body position and, when there are extra detections, compares features such as bounding-box size and head-to-pelvis distance. Correct known swaps before filtering or analysis.
3. **Fill short gaps and smooth the coordinates.** Convert missing detections to NaN and use linear interpolation to fill eligible gaps up to 12 frames, about 0.4 seconds at 30 frames per second. Then use a moving median to reduce spikes and jitter. The current 30-sample filter setting runs as a 31-sample window. The 12-frame cutoff is a working choice based on how much data was retained across the recordings. Compare filled segments with the video when assessing how well interpolation recovered the movement. [Egmose et al. (2017)](https://doi.org/10.3389/fpsyg.2017.02178) · [Passmore et al. (2024)](https://doi.org/10.1038/s41598-024-80202-x)
4. **Build one movement signal per joint.** For each of the eight selected upper-body joints, the preprocessing script combines the filtered x and y coordinates into distance from the image origin. The synchrony scripts calculate how that distance changes from one frame to the next, then remove a linear trend and standardize the values. This describes fluctuations in the stored movement signal. The same change can come from different directions of motion in the image.
5. **Compare the selected infant and parent signals.** Both measures look at movement rhythms over time. For example, 1 Hz corresponds to about one cycle per second. A heatmap shows which rhythms are present in the coordination estimate and when they occur.

## Reading WTC and WMS

| Measure | What to look for | Current settings |
| --- | --- | --- |
| **Wavelet transform coherence (WTC)** | Higher values indicate that movement at a particular rhythm is more closely related across the two signals. Phase arrows describe the relative timing where plotted. Lower frequencies draw on a longer stretch of movement around the selected frame. The shaded edge region marks estimates that are less reliable near recording boundaries. | The viewer uses Morlet wavelets. The exploratory summary focuses on 0.5–1.5 Hz in 10-second windows with 2 seconds of overlap. |
| **Windowed multiscale synchrony (WMS)** | Higher values indicate that the timing difference between the two signals stays more consistent within a window. For example, WMS can be high when the parent consistently moves after the infant. The value alone gives no direction for that offset. | The viewer uses roughly 4-second windows over 0.5–2 Hz. The window advances one sample at a time and the result appears at its right endpoint. |

WTC and WMS share the video timeline. At any one frame, WTC draws from nearby samples and WMS describes the window ending at that frame. An isolated dropped frame is interpolated in place to preserve the timeline. Longer gaps can leave blank cells where the calculation is unavailable. The gap cutoff varies by frequency for WTC. For WMS, a gap in either participant’s signal longer than half the window prevents calculation across that gap.

The viewer starts in `matlab` mode for WMS. This mode reproduces the phase histogram used in the released MATLAB implementation. `corrected` uses the full range of phase angles and the stated number of histogram bins. The modes can give different values on the same data, so record the mode and use it consistently when comparing recordings. The WMS plot shows the raw index, and the current WTC significance contours are exploratory. A bright region is a place to check against the video and compare with a chance baseline. [Grinsted et al. (2004)](https://doi.org/10.5194/npg-11-561-2004) · [Likens and Wiltshire (2021)](https://doi.org/10.1093/scan/nsaa130)

In dyad 25, some high-coherence periods matched visible interactions with a toy or the parent’s arm. Other periods showed low coherence for the same joint even though the two participants were interacting with different arms. One high-coherence region showed little visible shoulder movement. These examples are good starting points for checking joint selection, tracking quality, and whether a high value corresponds to meaningful movement.

## What to implement next

1. **Make one list of recordings for the analysis.** The tracking and interpolation work covered 68 dyads, while the video catalog has 78 entries. Confirm the eligible recordings and record each video, extracted and processed MAT file, frame rate, first keypoint frame, and any exclusions. Replace current demo-only file selection with a batch run driven by that list. Use the verified rate for both WTC and WMS.
2. **Resolve the preprocessing issues before running the whole dataset.** The gap-report script labels joint index 16 as Head, while the main joint map and threshold sweep use index 15. Verify the index against the skeleton, then regenerate the reports. Make the intermediate files compatible as well. Extracted MAT files use `person_0_2d` and `person_1_2d`, while the correction script writes `Infant` and `Parent`. Check the flagged recordings and decide which corrected files can be included.
3. **Check how much of the signal is usable.** Keep track of which frames are observed, interpolated, and still missing. Use a consistent rule for gaps at the start and end of a recording. Test the 12-frame cutoff by hiding short stretches of known movement, filling them, and comparing the estimates with the original values. Check how much signal is left for each joint and participant.
4. **Test the measures and compare real pairs with chance.** Start with signals whose timing is known so you can check frame alignment and the direction of the phase arrows. Add checks for stillness, weak movement signals, and recording edges. Then compare real dyads with pseudo-dyads, which pair an infant and parent from different recordings, or with time-shifted versions of the same dyad. Use the same joint pairs, frequency bands, and quality rules across the comparisons. [Fujiwara and Yokomitsu](https://doi.org/10.3758/s13428-021-01612-7) · [Grinspun et al.](https://doi.org/10.3758/s13428-024-02563-5)
5. **Define and test rupture and repair.** A rupture is an interruption in a previously coordinated pattern. A repair is a return to coordination. The proposed starting point is to look for a sustained fall and recovery in WMS, then check those events against independently coded video. Include clips with occlusion, stillness, or tracking swaps so the event rule can be tested against common false detections.

## Additional reading

- **Coordinated movement in spontaneous interaction.** Background for comparing movement across body parts and looking at when coordination occurs. [Koul et al. (2023)](https://pmc.ncbi.nlm.nih.gov/articles/PMC9958360/)
- **Classifying mother–baby synchrony from movement signals.** An example of a later modeling stage once the movement signals and synchrony measures have been validated. [Stamate et al. (2023)](https://research.gold.ac.uk/id/eprint/34294/)
