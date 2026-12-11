"""Show a dyad's video, wavelet coherence, and windowed multiscale synchrony."""

import argparse
from pathlib import Path
from time import monotonic

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import ScalarFormatter
from matplotlib.transforms import Bbox, TransformedBbox
from matplotlib.widgets import RadioButtons

from visualization.wtc.single_dyad_wtc_analysis import compute_wtc
from visualization.wms.wms_video_visualization import VideoWMSViewer
from visualization.wms.settings import WMS_MODES
from visualization.settings import (
    DEFAULT_FIRST_KEYPOINT_FRAME,
    KEYPOINTS_PATH,
    MOVEMENT_PATH,
    VIDEO_PATH,
)
from visualization.wtc.settings import (
    FREQUENCY_TICKS,
    MIN_SCALE_MULTIPLIER,
    PHASE_SCALE_STEP,
    PHASE_TIME_STEP,
)


class VideoWTCWMSViewer(VideoWMSViewer):
    """Use the WMS viewer's video, joint selectors, and playback controls."""

    def __init__(self, video_path, movement_path, keypoints_path, *, first_keypoint_frame=0):
        self.wtc_cache = {}
        self.wtc_colorbar = None
        super().__init__(video_path, movement_path, keypoints_path,
                         first_keypoint_frame=first_keypoint_frame)

    def _create_plot_axes(self):
        self.fig.suptitle("Infant–Parent Movement Synchrony")
        self.ax_video = self.fig.add_axes([0.07, 0.49, 0.75, 0.42])
        self.ax_wtc = self.fig.add_axes([0.06, 0.19, 0.35, 0.23])
        self.ax_wms = self.fig.add_axes([0.47, 0.19, 0.35, 0.23])
        mode_ax = self.fig.add_axes([0.845, 0.075, 0.15, 0.085])
        mode_ax.set_title("WMS mode", fontsize=10)
        self.wms_mode_radio = RadioButtons(
            mode_ax, WMS_MODES, active=WMS_MODES.index(self.wms_mode)
        )
        self.wms_mode_radio.on_clicked(self._set_wms_mode)

    def _set_wms_mode(self, mode):
        if mode != self.wms_mode:
            self.wms_mode = mode
            self._load_wms()
            self.ax_wms.set_xlim(self.ax_wtc.get_xlim())
            self.update(self.frame)
            self._last_tick = monotonic()

    def _load_joint_pair(self):
        pair = (self.infant_joint, self.parent_joint)
        if pair not in self.wtc_cache:
            dt = 1 / self.video_fps
            self.wtc_cache[pair] = compute_wtc(self.dyad_info, list(pair), MIN_SCALE_MULTIPLIER * dt, dt)

        super()._load_joint_pair()
        self.coherence, phase, coi, frequencies, significance = self.wtc_cache[pair]
        self.wtc_frames = self.first_keypoint_frame + 1 + np.arange(self.coherence.shape[1])
        self.wtc_times = self.wtc_frames / self.video_fps
        ax = self.ax_wtc
        ax.clear()
        ax.set_title(f"WTC: infant {pair[0]} / parent {pair[1]}")
        ax.set_xlabel("Video time (s)")
        ax.set_ylabel("Frequency (Hz)")
        ax.set_yscale("log", base=2)
        ax.set_yticks(FREQUENCY_TICKS)
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.set_ylim(frequencies.min(), frequencies.max())
        time_limit = max(self.wtc_times[-1], self.ax_wms.get_xlim()[1])
        ax.set_xlim(0, time_limit)
        self.ax_wms.set_xlim(0, time_limit)

        self.wtc_mesh = ax.pcolormesh(
            self.wtc_times, frequencies, np.ma.masked_all(self.coherence.shape),
            shading="auto", cmap="jet", vmin=0, vmax=1,
        )
        if self.wtc_colorbar is None:
            self.wtc_colorbar = self.fig.colorbar(
                self.wtc_mesh, ax=ax, label="Coherence", pad=0.01,
            )
        else:
            self.wtc_colorbar.update_normal(self.wtc_mesh)

        # Clip the significance contour, COI shading, and phase arrows at the
        # playback cursor so they follow the same reveal as the coherence mesh.
        self.wtc_reveal = Bbox.from_extents(0, 0, 0, 1)
        reveal_box = TransformedBbox(self.wtc_reveal, ax.get_xaxis_transform())
        threshold = np.where(significance > 0, significance, np.nan)
        above_threshold = self.coherence - threshold[:, None]
        contour = ax.contour(
            self.wtc_times, frequencies, above_threshold,
            levels=[0], colors="black", linewidths=1.5,
        )
        contour.set_clip_box(reveal_box)
        coi_frequency = np.divide(
            1, coi, out=np.full_like(coi, np.nan, dtype=float), where=coi > 0,
        )
        coi_fill = ax.fill_between(
            self.wtc_times, frequencies.min(), coi_frequency,
            where=coi_frequency >= frequencies.min(),
            alpha=0.6, color="gray", hatch="x",
        )
        coi_fill.set_clip_box(reveal_box)

        arrow_times, arrow_freqs = np.meshgrid(self.wtc_times[::PHASE_TIME_STEP], frequencies[::PHASE_SCALE_STEP])
        significant = (above_threshold[::PHASE_SCALE_STEP, ::PHASE_TIME_STEP] > 0) & np.isfinite(phase[::PHASE_SCALE_STEP, ::PHASE_TIME_STEP])
        angles = phase[::PHASE_SCALE_STEP, ::PHASE_TIME_STEP][significant]
        if angles.size:
            arrows = ax.quiver(
                arrow_times[significant], arrow_freqs[significant],
                np.cos(angles), np.sin(angles), units="width", pivot="mid",
                headwidth=3, width=0.002, scale=50, color="black", zorder=6,
            )
            arrows.set_clip_box(reveal_box)
        self.wtc_cursor = ax.axvline(0, color="white", lw=1.5, ls="--", zorder=7)
        self._last_tick = monotonic()

    def update(self, frame):
        super().update(frame)
        video_time = self.frame / self.video_fps
        masked = np.ma.array(
            self.coherence,
            mask=~np.isfinite(self.coherence) | (self.wtc_frames > self.frame),
        )
        self.wtc_mesh.set_array(masked.ravel())
        self.wtc_reveal.x1 = min(video_time, self.ax_wtc.get_xlim()[1])
        self.wtc_cursor.set_xdata([video_time, video_time])
        self.fig.canvas.draw_idle()

    def play(self, event):
        if not self.playing and self.frame < self.frame_count - 1:
            self._last_tick = monotonic()
            self._fractional_frames = 0.0
            super().play(event)

    def advance_frame(self):
        if not self.playing:
            return
        now = monotonic()
        elapsed_frames = (now - self._last_tick) * self.video_fps * self.speed
        elapsed_frames += self._fractional_frames
        delta = int(elapsed_frames)
        self._last_tick = now
        self._fractional_frames = elapsed_frames - delta
        if delta:
            next_frame = min(self.frame + delta, self.frame_count - 1)
            self.slider.set_val(next_frame)
            if next_frame == self.frame_count - 1:
                self.pause(None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", default=VIDEO_PATH, type=Path)
    parser.add_argument("--movement", default=MOVEMENT_PATH, type=Path,
                        help="Processed movement signals (.mat)")
    parser.add_argument("--keypoints", default=KEYPOINTS_PATH, type=Path,
                        help="Extracted 2D keypoints (.mat)")
    parser.add_argument("--first-keypoint-frame", type=int,
                        help="Zero-based video frame of the first sample in both MAT files")
    args = parser.parse_args()
    for path in (args.video, args.movement, args.keypoints):
        if not path.is_file():
            parser.error(f"File not found: {path}")
    first_frame = args.first_keypoint_frame
    if first_frame is None:
        default_inputs = (Path(VIDEO_PATH), Path(MOVEMENT_PATH), Path(KEYPOINTS_PATH))
        inputs = (args.video, args.movement, args.keypoints)
        first_frame = DEFAULT_FIRST_KEYPOINT_FRAME if inputs == default_inputs else 0
    if first_frame < 0:
        parser.error("--first-keypoint-frame must be nonnegative")
    viewer = VideoWTCWMSViewer(args.video, args.movement, args.keypoints,
                               first_keypoint_frame=first_frame)
    try:
        plt.show()
    finally:
        viewer.close(None)


if __name__ == "__main__":
    main()
