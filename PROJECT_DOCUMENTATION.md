# Quantifying Movement Synchrony in Infant-Parent Dyads During Freeplay using Human Pose Estimation and Wavelet Analysis

**Last Updated | December 11, 2026**

The goal is to understand how infants and parents coordinate their movements while playing together. The analysis tracks selected joints in video and looks for periods when the infant’s and parent’s movements follow a consistent pattern. For example, the infant might reach while the parent moves a toy, or one person might turn their head shortly after the other.

The project has a working pipeline for extracting and cleaning joint movement signals and a viewer that shows two synchrony measures alongside the video. Dyad 25 is the demonstration recording. The next step is to check that the pipeline works across eligible recordings and determine whether the patterns it finds are stronger than expected by chance.

### Research milestones by topic

- **Pose estimation.** OpenPose overlays revealed missed infants, false detections and identity errors. The workflow now includes upper-body exports and frame-by-frame checks.
- **Participant tracking.** After the switch to MeTRAbs, tracking expanded from 54 to 68 dyads. The pipeline generates joint traces and resolves extra detections.
- **Preprocessing.** Filter comparisons and a gap-length sweep led to a 12-frame interpolation limit and review of recordings with prolonged losses or swaps.
- **Wavelet coherence.** The wavelet coherence viewer uses first differences of position and supports comparisons across frequency bands, phases and joint pairs.
- **Phase stability.** The combined viewer displays windowed multiscale synchrony alongside coherence, with shared playback controls and support for missing data.

### What the evidence supports

The clearest result so far concerns how to measure coordination. In one toy handoff, the infant reached with the right arm while the parent used the left. A comparison of right elbows missed the exchange. In another clip, both right shoulders looked still despite high coherence. These observations explain why the viewer shows joint markers and video alongside the estimates.

These examples illustrate how the methods work. They do not establish how common coordination is across families or whether a change in a heatmap reliably marks a change in the interaction.

Sources throughout refer to the lab PDFs in the local `research documentation/` folder. Numbers refer to PDF pages, counting the title slide. The dyad 25 video notes (pp. 2–5) document both examples above.

<!-- page -->

## Quick Start

Run the combined viewer from the repository root. It uses dyad 25 and the configured lab data paths by default.

```bash
python -m visualization.wtc_wms_video_visualization
```

The video is at the top, with WTC on the bottom left and WMS on the bottom right. Select one infant joint and one parent joint, then move the frame slider to see how both measures change during the same interaction. Start with a pair such as the infant neck and parent right elbow. Try the same joint on both participants, then compare different joints when they use different body parts during an interaction.

The viewer needs an MP4, an extracted 2D keypoint MAT file for the markers, and a processed movement MAT file for the heatmaps. For another recording, use `--video`, `--keypoints`, and `--movement`. If the first sample in both MAT files starts after the first video frame, pass its zero-based frame number with `--first-keypoint-frame`. The configured dyad 25 export starts at frame 1. Confirm the recording’s sampling rate before comparing frequency bands. The viewer uses the video FPS for WTC and still uses 27.49 Hz for WMS when alternate files are supplied.

### NOTE: Temporal Misalignment in Video Visualization

240 was used in the example visualization as it corresponded to the total duration of Dyad 25's recording. However, this must be changed for your own video. If using the 3HYPER FREEPLAY videos, obtain the desired FPS from `video_json` based on the `id` attribute and divide the total number of frames by the number. This quotient will be the duration needed to align the movements with the original video stream.

### Repository Guide

| Folder | What to look for |
| --- | --- |
| `config/` | Recording catalog, joint definitions, and data paths |
| `preprocessing/labelling/` | Participant tracking, manual swap correction, and identity checks |
| `preprocessing/filtering_interpolation/` | Gap filling, filtering, movement export, and cutoff comparisons |
| `visualization/wtc/` and `visualization/wms/` | Metric calculations and individual viewers |
| `visualization/` | Combined viewer and shared missing-data handling |
| `outputs/` | Gap reports, interpolation summaries, and saved figures |

Sources — OpenPose evaluation, p. 3. Wavelet analysis and video notes, pp. 6–8. See the `README.md` for installation instructions.

### Additional reading

- **Coordinated movement in spontaneous interaction.** Background for comparing movement across body parts and looking at when coordination occurs. [Koul et al. (2023)](https://pmc.ncbi.nlm.nih.gov/articles/PMC9958360/)
- **Classifying mother–baby synchrony from movement signals.** An example of a later modeling stage once the movement signals and synchrony measures have been validated. [Stamate et al. (2023)](https://research.gold.ac.uk/id/eprint/34294/)

<!-- page -->

## The Pipeline

### Data extraction

![Process diagram from prerecorded free-play video to the synchronized WTC and WMS viewer](outputs/images/documentation/pipeline-diagram.png)

MeTRAbs estimates joint locations for each detected person in each frame. The analysis uses the 2D image coordinates. Small body size, objects in the scene, and one participant blocking the other can all lead to missing or incorrect detections. The first version of the project used OpenPose. [Sárándi et al., MeTRAbs](https://arxiv.org/abs/2007.07227) · [Cao et al., OpenPose](https://arxiv.org/abs/1812.08008)

### Findings from OpenPose

The initial trial used OpenPose BODY_25 for both participants. The separate face and hand models were omitted to reduce processing time. Even with that choice, the reported run took 12–15 minutes per clip. Processing throughput and the source video frame rate describe different things. Only the latter sets the time axis for movement analysis.

The skeleton overlays exposed three recurring problems. A parent passing a toy could cover the infant’s arm. A basket could hide much of the smaller participant for an extended period. A sideways seating position could keep one side of the parent out of view. Toys, wires and chair legs also generated false detections.

These examples matter for interpretation. A missing elbow during a handoff can coincide with the very behavior under study. Before comparing joint pairs, check whether one pair loses more observations during close contact. A summary based only on visible frames may disproportionately represent quieter parts of play.

### MeTRABs

The pipeline generated movement traces for both participants after the switch to [MeTRAbs](https://github.com/isarandi/metrabs). Duplicate detections and missed infants persisted. The project therefore still needs a separate tracking stage. The recaps provide no paired accuracy benchmark for the two estimators.

The current SMPL skeleton has 24 joints. The analysis selects the neck, head, both clavicles, both shoulders and both elbows. These are image-plane coordinates. Camera distance and viewing angle affect apparent movement, so avoid reporting distances in centimeters.

Sources — OpenPose evaluation, pp. 3–13. MeTRAbs extraction and tracking, pp. 2–5. Current joint definitions are in `config/settings.py`.

<!-- page -->

## Keeping participant identities consistent

Track the same two participants across frames and review sections where the labels appear to switch. The tracking code uses changes in body position and, when there are extra detections, compares features such as bounding-box size and head-to-pelvis distance. Correct known swaps before filtering or analysis.

### Why the first rules needed refinement

The OpenPose output was reduced from 25 to 15 joints. The export omitted confidence scores and stored two coordinates per joint over roughly 6,500–7,200 frames. The fraction of missing joints helped identify nonhuman detections. Head-to-body proportions helped distinguish the infant from the parent.

Both rules depended on seeing enough of each body. When an infant disappeared behind a toy, the remaining points could be too sparse to estimate proportions. A spike in the infant’s mid-hip trace illustrated another ambiguity. A sudden change in position could reflect a label error or a real movement. The video and the other person’s trace can help distinguish the two.

Clustering and blind source separation were also considered for separating mixed signals. Both approaches face a practical difficulty. During close interaction the participants’ locations can overlap, making spatial separation especially difficult at moments of interest.

### Handling Extra Detections

The updated tracking algorithm resolves duplicate detections instead of dropping problematic frames. For frames with at least three detections, Hungarian assignment chooses one-to-one matches that minimize total cost. Three features contribute to that cost.

- **Detection confidence** provides evidence about the current candidate.
- **Change in bounding-box area** measures how much the candidate’s apparent size differs from the preceding frame.
- **Change in head-to-pelvis height** provides a second check on body size when a candidate changes position.

The recap reported improved tracking as the dataset grew from 54 to 68 dyads. It gave no error rate. A low assignment cost can still select the wrong person after a long occlusion.

### Review before filling gaps

Inspect both tracks on either side of a suspected switch. Mark the first and last affected frames, correct the labels, then regenerate movement signals. Interpolating between two different people can create a smooth path across the image that neither person traveled.

**File check.** Extracted MAT files use `person_0_2d` and `person_1_2d`. The correction script writes `Infant` and `Parent`. Verify the mapping before reprocessing.

Sources — Joint keypoint postprocessing, pp. 2–8. MeTRAbs extraction and tracking, p. 5. Hungarian assignment, pp. 2–5.

<!-- page -->

## Filtering and interpolation

### What the filter comparisons showed

The postprocessing review separated small fluctuations from isolated large jumps. The filter comparison covered both infant and parent signals under two conditions. The cleaner traces showed what the filters could remove. Recordings with long gaps exposed behavior that would be easy to miss in a clean example.

**Mostly complete traces.** In the infant example, a moving median removed sharp spikes and a Butterworth low-pass filter smoothed the remaining variation. The parent trace had less noise to begin with. The second filter reduced the small residual jitter visible in the enlarged plot.

**Incomplete traces.** Near a long infant gap, the Butterworth output fell toward zero. In the parent example it appeared to connect observations on opposite sides of a gap that might also contain an identity swap. Neither shape supplies evidence of what the participant actually did while hidden. This is why visual smoothness alone is a poor way to select a filter.

### Interpolation

Video overlays showed linear and cubic spline estimates for both participants before and after filtering. Linear interpolation connects the two observed endpoints at a constant rate. A spline can curve between them. If an elbow changes direction behind a toy, the two endpoints alone cannot establish the timing or extent of that turn.

Other options included segment-wise filtering, local interpolation and particle filtering. The slides show examples without a numerical comparison of reconstruction errors. The analysis proceeded with a bounded linear rule whose effect on data retention could be measured across recordings.

### Current processing order

Convert missing detections to NaN and use linear interpolation to fill eligible gaps up to 12 frames, about 0.4 seconds at 30 frames per second. Then use a moving median to reduce spikes and jitter. The current 30-sample filter setting runs as a 31-sample window. The 12-frame cutoff is a working choice based on how much data was retained across the recordings. Compare filled segments with the video when assessing how well interpolation recovered the movement. [Egmose et al. (2017)](https://doi.org/10.3389/fpsyg.2017.02178) · [Passmore et al. (2024)](https://doi.org/10.1038/s41598-024-80202-x)

At 30 frames per second the median window spans about one second. A useful check is to compare a brief reach before and after smoothing. Record whether the peak shifts, shrinks or disappears, especially when the reach overlaps a filled gap.

**Proposed validation.** Hide known stretches of movement, reconstruct them and compare the estimates with the observed coordinates. Repeat for quiet periods and fast reaches. Retain separate flags for observed, filled and missing frames, with an explicit rule for gaps at recording boundaries.

Sources — Postprocessing Methods, pp. 10–11. Approaches to Filtering Joint Keypoint Data, pp. 2–10. Interpolation Methods for Joint Keypoint Data, pp. 3–12.

<!-- page -->

## Why the interpolation cutoff is 12 frames

Published criteria varied substantially. Some studies limited each gap to five or twenty frames. Another considered the fraction of the entire recording that was missing. Those rules answer different questions. A recording with little total loss can still contain a single long interruption, while dozens of short gaps may all meet a per-gap limit.

### How the threshold was tested

For each dyad, the threshold sweep varied the maximum eligible gap from 5 to 30 frames. The analysis counted eligible gaps and calculated the percentages of frames recovered and lost at each cutoff, then compared summary statistics across dyads. A few recordings with extensive loss pulled the mean upward, so the median better represented a typical recording.

**Gap counts.** The slides report that roughly 80–90% of gaps lasted 1–10 frames. Single-frame gaps were most frequent for both participants, with a smaller peak at ten frames. The unit matters here. A single 100-frame gap accounts for as much missing time as 100 isolated drops, although it contributes only one event to the histogram.

**Frames retained.** The parent curve was comparatively flat because most parent traces had little loss. The infant curve changed in steps because many dyads had no gaps of particular lengths. The slides describe a drop around 12 frames, with smaller gains as the threshold increased further.

![Median head data loss by maximum gap length](outputs/images/documentation/head-data-loss.png)

### Decision and limits

The 12-frame cutoff balances data retention against the risk of estimating long stretches of movement. That corresponds to 0.40 seconds at 30 Hz and about 0.44 seconds at 27.49 Hz. A fixed frame count therefore permits different durations across videos.

The sweep did not measure the support around each gap. Several short gaps separated by single observations can pass the rule while leaving little direct evidence of a trajectory. Flag those clusters separately when reviewing a signal.

Sources — Interpolation Thresholds for Joint Keypoint Data, pp. 3–9. The figure shows the repository’s head analysis. The gap report calls index 16 Head while the joint map and sweep use 15. Resolve the discrepancy before regenerating reports.

<!-- page -->

## Reviewing recordings for inclusion

The review assessed the effects of the 12-frame rule using four measures per participant. It counted accepted and rejected gaps, measured the longest rejection, calculated the duration retained and measured how much of that retained duration came from interpolation.

A long retained recording can still rely heavily on estimated positions. Conversely, one long loss can leave two useful stretches of observed movement. The retention figure also omitted some traces with no gaps or with every gap filled. Absence from the figure alone cannot determine eligibility.

### Recordings flagged for missing data

| Dyad | Participant | Observed data loss |
| --- | --- | --- |
| 78 | Infant | The longest rejected gap lasted 541 frames, about 18 seconds at 30 Hz. |
| 76 | Parent | One gap exceeded 1,000 frames, more than half a minute. |
| 57 | Infant | More than 300 gaps, over half the video lost and a high fraction of interpolated data in the remainder. |
| 112 | Infant | Little usable duration remained. Its gap distribution received a separate review. |

For 78 and 76, inspect what remains on both sides of the longest gap. For 57 and 112, determine whether enough continuous paired data remain for the intended analysis. Adding up isolated usable seconds can overstate the number of complete analysis windows.

### Identity errors require a separate decision

The slides flagged isolated errors and a swap lasting roughly the final 90 seconds in dyad 108. Dyad 40 had an extended swap, and dyad 59 had a swap of about 35 seconds at the end. One proposed option was to remove the affected intervals. A swapped trace can have complete coordinates throughout, so a missing-data report alone will miss it.

### Proposed inclusion record

For each flag, record the affected participant, joint, frame range, reason and action taken. Preserve the original frame numbers when removing a segment. Following correction, verify the markers against the video and recalculate the duration for which both selected joints are usable. Keep the review status separate from the final inclusion decision. These seven flags do not establish the final sample size.

**Next step.** Reconcile the 68 tracked dyads with the 78 catalog entries. Record all three input paths, verified frame rate, first keypoint frame and exclusions in one batch list. Use the same verified rate for both measures.

Sources — Dyad Exclusion and Finalizing Interpolation Threshold, pp. 2–13. See `outputs/interpolation_model/` for the per-video workbook.

<!-- page -->

## From position to wavelet coherence

### Why the input changed

The first wavelet runs produced warnings about high lag-one autocorrelation. Each position sample was very similar to the preceding one. Even after detrending and normalization, both example signals had a coefficient near 0.99. That raised concerns about interpreting significance contours, particularly at low frequencies.

Original and processed positions showed similar persistence. Filtering alone was an unlikely explanation. Taking first differences resolved the reported warning in the trial. The change also narrowed the behavioral question to how the two signals fluctuate from frame to frame.

For each of the eight selected upper-body joints, the preprocessing script combines the filtered x and y coordinates into distance from the image origin. The synchrony scripts calculate how that distance changes from one frame to the next, then remove a linear trend and standardize the values. This describes fluctuations in the stored movement signal. The same change can come from different directions of motion in the image.

For example, a joint moving from (3, 4) to (4, 3) stays five units from the image origin. Its stored difference is zero even though the point moved. This distinction matters when a video shows an obvious reach with a weak trace. Check the x and y coordinates separately before concluding the joint was still.

### Reading wavelet transform coherence (WTC)

A continuous wavelet transform describes how one signal varies over time at different frequencies. The cross-wavelet transform highlights power shared by two signals. Coherence normalizes their local relationship. A high value can occur even when there is little visible movement, so review the underlying traces as well.

The viewer uses Morlet wavelets. At 1 Hz a cycle lasts one second. At 0.25 Hz it lasts four seconds, so a low-frequency feature draws on a longer stretch of play. Treat the shaded region near the recording edges cautiously. There is less surrounding signal to support the estimate.

The exploratory summary averages over 0.5–1.5 Hz in ten-second windows with two seconds of overlap. An alternative band under consideration was 0.5–2 Hz. Record the band used for each export. A feature at 0.25 Hz will be visible on a broad heatmap yet absent from either summary.

### Validation against chance

Start with signals whose timing is known so you can check frame alignment and the direction of the phase arrows. Add checks for stillness, weak movement signals, and recording edges. Then compare real dyads with pseudo-dyads, which pair an infant and parent from different recordings, or with time-shifted versions of the same dyad. Use the same joint pairs, frequency bands, and quality rules across the comparisons. [Fujiwara and Yokomitsu](https://doi.org/10.3758/s13428-021-01612-7) · [Grinspun et al.](https://doi.org/10.3758/s13428-024-02563-5)

Sources — Wavelet Analysis for Joint Keypoint Data, pp. 3–11. Wavelet analysis and video notes, pp. 1, 6–7. [Grinsted et al. (2004)](https://doi.org/10.5194/npg-11-561-2004)

<!-- page -->

## Dyad 25 in the video and heatmap

The video review paired selected regions of high and low coherence with the corresponding clips. The times below are seconds from the recording start. Each comparison uses the same named joint on both people unless otherwise indicated. These selected clips illustrate how to check an estimate. They cannot establish how often a pattern occurs.

### A shared action and a missed exchange

**85–92 s · Right elbows · 0.25–1 Hz · High.** The parent held a toy train and the infant pushed the parent’s arm away. The plot showed rightward arrows, consistent with an in-phase pattern. This is a useful example of coordinated movement during refusal. The value alone says little about whether the participants agreed.

**112–119 s · Right elbows · 0.5–1 Hz · Low.** Both participants leaned toward one another during a handoff. The infant extended the right arm while the parent offered the toy with the left. The parent’s right elbow stayed relatively still. Replay the interval with the infant right elbow and parent left elbow selected. The notes propose this comparison but give no measured increase for the new pair.

### One episode, different answers across joints

**150–160 s · Neck · 0.12–0.25 Hz · Low.** During toy-phone play the infant turned quickly while the parent remained relatively still. The head comparison at 154–164 seconds also showed low coherence at 0.03–0.12 Hz. A response to a parent’s voice may involve movement from only one participant.

**147–161 s · Left shoulders · 0.25–0.5 Hz · High.** In the overlapping interval the infant raised the shoulders and the parent followed. Both the body part and frequency band changed between comparisons. The clips motivate testing joint-specific hypotheses, but they cannot isolate the effect of joint choice alone.

### A check against false positives

**14–21 s · Right shoulders · 0.25–1 Hz · High.** The video showed little shoulder movement while the participants faced one another. Inspect marker jitter, movement amplitude and interpolation before assigning a behavioral interpretation.

The phase key labels right and left arrows as in-phase and anti-phase, with up for parent-leading and down for infant-leading. Verify vertical direction against known delays and the plotting convention before reporting who led. Weak coherence makes phase difficult to interpret.

**Proposed review protocol.** Have independent reviewers mark movement onset, joint, side and visibility before seeing the heatmaps. Include stillness, occlusion and known tracking errors. Compare those annotations with the estimates and retain disagreements for review.

Sources — Visualizing Infant-Parent Synchrony From WTC, pp. 2–4. Wavelet analysis and video notes, pp. 2–6.

<!-- page -->

## Phase stability, rupture and repair

The aim was to measure how stable the timing relationship was within each window. Coherence alone cannot distinguish simultaneous movement from a steady delay, and phase arrows become difficult to interpret when coherence is weak. Windowed multiscale synchrony (WMS) summarizes the distribution of phase differences at each frequency.

### Reading the synchronization index

WMS groups phase differences into bins and uses their entropy to measure concentration. A consistent offset concentrates observations in a few bins and produces a higher index. A broad distribution produces a lower one. Both a stable delay and repeated simultaneous movement can yield a high value. Inspect phase and video for direction. [Likens and Wiltshire (2021)](https://doi.org/10.1093/scan/nsaa130)

The viewer uses roughly four-second windows over 0.5–2 Hz, advancing one sample at a time. It places the result at the right endpoint. At 90 seconds the estimate therefore summarizes approximately 86–90 seconds. Adjacent estimates share nearly all their samples.

WTC and WMS share the video timeline. At any one frame, WTC draws from nearby samples and WMS describes the window ending at that frame. An isolated dropped frame is interpolated in place to preserve the timeline. Longer gaps can leave blank cells where the calculation is unavailable. The gap cutoff varies by frequency for WTC. For WMS, a gap in either participant’s signal longer than half the window prevents calculation across that gap.

The viewer defaults to `matlab`, which wraps phase at one radian and uses one fewer histogram bin than the normalization assumes. The `corrected` mode uses the full circle and matching bin counts. Record the mode with each result. The viewer displays raw WMS and exploratory WTC contours. Neither establishes that coordination exceeds chance.

### A proposed test for rupture and repair

A rupture interrupts an established pattern of coordination. A repair occurs when coordination returns. The proposed method uses a falling index to locate interruptions and a rising index to locate recovery. A decline may also follow occlusion or stillness. First require evidence of a stable pattern, then identify sustained changes and check the corresponding clips independently. Duration and magnitude thresholds remain open. A blank interval supplies no evidence of rupture.

## Future Work

### What to report after validation

For each planned comparison, report the number of eligible dyads, usable paired duration, fraction interpolated and results for both real and comparison pairs. Keep a separate count of video-confirmed events and disagreements. Report whether the conclusions change when heavily interpolated intervals are removed.

Sources — Windowed Multiscale Synchrony for Dyadic Joint Movement Analysis, pp. 3–10. [Released MATLAB implementation](https://github.com/aaronlikens/wms)
