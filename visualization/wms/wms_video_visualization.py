"""Interactive video + WMS viewer, adapted from the user's WTC viewer.

Requires: numpy, scipy, matplotlib, opencv-python, visualization.wms.wms_matlab
Project loaders: visualization.wtc.single_dyad_wtc_analysis.load_data_mat
                 preprocessing.missing_gaps_stats.import_data

Run: python -m visualization.wms.wms_video_visualization
Edit paths, joint indices, and WMS_FS in CONFIG below.

WMS is computed on demand and cached per selected infant/parent joint pair.
The heatmap reveals columns up to the current video time; a cursor shows
the current frame. WMS time is the RIGHT END of each analysis window.
"""
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, Slider, RadioButtons
from visualization.wms.wms_matlab import compute_wms

# Keep the same data-loading conventions as your earlier visualization.
from visualization.wtc.single_dyad_wtc_analysis import load_data_mat, DESIRED_JOINT_NAMES, preprocess_signal
from preprocessing.missing_gaps_stats import import_data

# ---------------------------- CONFIG ----------------------------
VIDEO_PATH = "/mnt/e/IN-PERSON EXPERIMENT RECORDINGS/3HYPER FREEPLAY/3HYPER DV FREEPLAY/3HYPER.025 FREEPLAY DV.mp4"
MOVEMENT_PATH = "/mnt/c/3HYPER FREEPLAY DV METRABs/MATLAB Keypoints 2/2D Keypoints Processed/3HYPER.025 FREEPLAY DV PROCESSED 2D Keypoints.mat"
KEYPOINTS_PATH = "/mnt/c/3HYPER FREEPLAY DV METRABs/MATLAB Keypoints 2/2D Keypoints/3HYPER.025 FREEPLAY DV EXTRACTED 2D Keypoints.mat"

# IMPORTANT: Verify these match YOUR actual joint ordering.
# Original script mapped 8 desired joints to indices 12..19.
JOINT_NAMES = DESIRED_JOINT_NAMES
JOINT_INDICES = list(range(12, 20))
JOINT_TO_INDEX = dict(zip(JOINT_NAMES, JOINT_INDICES))

INITIAL_INFANT_JOINT = "Neck"
INITIAL_PARENT_JOINT = "Right Elbow"
WMS_FS = 27.49       # Hz used by the WMS estimator
# The dyad 25 MAT export starts with frame0001 keypoints.json.
DEFAULT_FIRST_KEYPOINT_FRAME = 1
PLAYBACK_SPEED = 1.0
WMS_KWARGS = dict(window_seconds=4.0, minfreq=0.5, maxfreq=2.0,
                  mincycle=3, maxcycle=10, nfreqs=240, loglinear=1,
                  wavelet_length=4.0, mode="matlab",
                  compute_median=False)
# ---------------------------------------------------------------


def get_signal(dyad_info, person, joint):
    """Extract a single 1D signal, without changing the supplied data."""
    try:
        values = np.asarray(dyad_info[person][joint], dtype=float).squeeze()
    except (KeyError, TypeError) as exc:
        raise KeyError(f"Cannot find movement signal {person}/{joint}") from exc
    if values.ndim != 1:
        raise ValueError(f"{person}/{joint}: expected 1D movement signal, got {values.shape}")
    return values


def joint_point(joints, person, joint, frame):
    """Return 2D keypoint position from (joint, x/y, frame) arrays."""
    idx = JOINT_TO_INDEX[joint]
    data = np.asarray(joints[person])
    if data.ndim != 3 or data.shape[1] < 2 or idx >= data.shape[0] or not 0 <= frame < data.shape[2]:
        return np.array([[np.nan, np.nan]])
    point = np.asarray(data[idx, :2, frame], dtype=float)
    return point.reshape(1, 2) if np.all(np.isfinite(point)) else np.array([[np.nan, np.nan]])


class VideoWMSViewer:
    def __init__(self, video_path, movement_path, keypoints_path, *, first_keypoint_frame=0):
        self.first_keypoint_frame = first_keypoint_frame
        self.cap = cv2.VideoCapture(str(video_path))
        if not self.cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")
        self.video_fps = float(self.cap.get(cv2.CAP_PROP_FPS))
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if self.video_fps <= 0 or self.frame_count < 1:
            raise ValueError("Video has invalid frame rate or frame count")
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.dyad_info = load_data_mat(str(movement_path))
        self.joint_info = import_data(str(keypoints_path))
        self.infant_joint = INITIAL_INFANT_JOINT
        self.parent_joint = INITIAL_PARENT_JOINT
        self.wms_mode = WMS_KWARGS["mode"]
        self.cache = {}
        self.frame = 0
        self.playing = False
        self.speed = PLAYBACK_SPEED
        self._radio_busy = False
        self._frame_cache = None
        self._last_frame = None

        self.fig = plt.figure(figsize=(15, 9))
        self._create_plot_axes()
        self.ax_video.set_xlim(0, self.width)
        self.ax_video.set_ylim(self.height, 0)
        self.ax_video.set_aspect("equal", adjustable="box")
        self.ax_video.set_title("Video (infant: red; parent: blue)")
        self.ax_video.set_xticks([])
        self.ax_video.set_yticks([])
        self.video_image = self.ax_video.imshow(
            np.zeros((max(self.height, 1), max(self.width, 1), 3), dtype=np.uint8),
            extent=(0, self.width, self.height, 0), interpolation="nearest")
        self.infant_scatter = self.ax_video.scatter([], [], c="red", s=55, zorder=3, label="Infant")
        self.parent_scatter = self.ax_video.scatter([], [], c="deepskyblue", s=55, zorder=3, label="Parent")
        self.ax_video.legend(loc="upper right")

        self.ax_wms.set_ylabel("Frequency (Hz)")
        self.ax_wms.set_xlabel("Video time (s; window endpoint)")
        self.ax_wms.set_ylim(WMS_KWARGS["minfreq"], WMS_KWARGS["maxfreq"])
        self.ax_wms.set_yscale("linear")
        self.ax_wms.set_ylim(0.5, 2.0)
        self.ax_wms.set_yticks(np.arange(0.5, 2.01, 0.25))
        self.mesh = None
        self.colorbar = None
        self.cursor = self.ax_wms.axvline(0, color="white", lw=1.5, ls="--", zorder=5)
        self.time_text = self.fig.text(0.46, 0.105, "", ha="center")

        slider_ax = self.fig.add_axes([0.15, 0.08, 0.64, 0.022])
        self.slider = Slider(slider_ax, "Frame", 0, max(1, self.frame_count - 1),
                             valinit=0, valstep=1)
        self.slider.on_changed(self._on_slider)

        self.buttons = []
        for label, xpos, cb in [
            ("Play", 0.13, self.play), ("Pause", 0.23, self.pause),
            ("Reset", 0.33, self.reset), ("< Step", 0.43, self.step_back),
            ("Step >", 0.53, self.step_forward),
            ("Speed -", 0.63, self.slower), ("Speed +", 0.73, self.faster)]:
            ax = self.fig.add_axes([xpos, 0.025, 0.09, 0.036])
            button = Button(ax, label)
            button.on_clicked(cb)
            self.buttons.append(button)

        ax_i = self.fig.add_axes([0.845, 0.56, 0.15, 0.29])
        ax_p = self.fig.add_axes([0.845, 0.20, 0.15, 0.29])
        ax_i.set_title("Infant joint", fontsize=10)
        ax_p.set_title("Parent joint", fontsize=10)
        self.infant_radio = RadioButtons(ax_i, JOINT_NAMES,
                                          active=JOINT_NAMES.index(self.infant_joint))
        self.parent_radio = RadioButtons(ax_p, JOINT_NAMES,
                                          active=JOINT_NAMES.index(self.parent_joint))
        self.infant_radio.on_clicked(self._set_infant)
        self.parent_radio.on_clicked(self._set_parent)

        self.timer = self.fig.canvas.new_timer(interval=33)
        self.timer.add_callback(self.advance_frame)
        self.fig.canvas.mpl_connect("close_event", self.close)
        self._load_joint_pair()
        self.update(0)

    def _create_plot_axes(self):
        self.ax_video = self.fig.add_axes([0.08, 0.48, 0.75, 0.43])
        self.ax_wms = self.fig.add_axes([0.08, 0.17, 0.75, 0.23])
        self.fig.suptitle("Infant–Parent Movement | Video and Windowed Multiscale Synchrony")

    def _load_joint_pair(self):
        self._load_wms()

    def _read_frame(self, frame):
        if frame == self._last_frame and self._frame_cache is not None:
            return self._frame_cache
        if self._last_frame is None or frame != self._last_frame + 1:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame))
        ok, bgr = self.cap.read()
        if not ok:
            self._last_frame = None
            return None
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        self._last_frame, self._frame_cache = frame, rgb
        return rgb

    def _load_wms(self):
        key = (self.infant_joint, self.parent_joint, self.wms_mode)
        if key not in self.cache:
            x = preprocess_signal(get_signal(self.dyad_info, "Infant", key[0]))
            y = preprocess_signal(get_signal(self.dyad_info, "Parent", key[1]))
            if len(x) != len(y):
                raise ValueError(f"Signals for {key} have different lengths: {len(x)}, {len(y)}")
            print(f"Computing WMS ({self.wms_mode}) for infant {key[0]} / "
                  f"parent {key[1]} ({len(x)} samples)")
            settings = dict(WMS_KWARGS, mode=self.wms_mode)
            self.cache[key] = compute_wms(x, y, fs=WMS_FS, **settings)
        self.results = self.cache[key]
        self.wms = self.results["WMS"]
        # MATLAB reports one-based window endpoints on the differenced series.
        # Difference sample i spans keypoint samples i and i+1. Its end is
        # therefore keypoint sample i+1 on the zero-based video frame grid.
        self.wms_end_frames = self.first_keypoint_frame + np.rint(
            self.results["time"] * WMS_FS
        ).astype(int)
        self.times = self.wms_end_frames / self.video_fps
        self.frequencies = self.results["frequencies"]
        if self.mesh is not None:
            self.mesh.remove()
            self.mesh = None
        self.mesh = self.ax_wms.pcolormesh(
            self.times, self.frequencies,
            np.ma.masked_all(self.wms.shape),
            shading="auto", cmap="viridis", vmin=0, vmax=1)
        if self.colorbar is None:
            self.colorbar = self.fig.colorbar(self.mesh, ax=self.ax_wms,
                                               label="WMS", pad=0.01)
        else:
            self.colorbar.update_normal(self.mesh)
        self.ax_wms.set_xlim(0, max(self.times[-1], self.frame_count/self.video_fps))
        self.ax_wms.set_title(f"WMS ({self.wms_mode}): infant {key[0]} / parent {key[1]}")

    def _set_infant(self, label):
        if label != self.infant_joint:
            self.infant_joint = label
            self._load_joint_pair()
            self.update(self.frame)

    def _set_parent(self, label):
        if label != self.parent_joint:
            self.parent_joint = label
            self._load_joint_pair()
            self.update(self.frame)

    def _on_slider(self, value):
        self.update(int(value))

    def update(self, frame):
        self.frame = int(np.clip(frame, 0, self.frame_count - 1))
        rgb = self._read_frame(self.frame)
        if rgb is not None:
            self.video_image.set_data(rgb)
        keypoint_frame = self.frame - self.first_keypoint_frame
        self.infant_scatter.set_offsets(joint_point(
            self.joint_info, "infant", self.infant_joint, keypoint_frame))
        self.parent_scatter.set_offsets(joint_point(
            self.joint_info, "parent", self.parent_joint, keypoint_frame))

        video_time = self.frame / self.video_fps
        n_visible = int(np.searchsorted(self.wms_end_frames, self.frame, side="right"))
        masked = np.ma.masked_all(self.wms.shape)
        if n_visible > 0:
            masked[:, :n_visible] = np.ma.masked_invalid(self.wms[:, :n_visible])
        self.mesh.set_array(masked.ravel())
        self.cursor.set_xdata([video_time, video_time])
        self.time_text.set_text(
            f"Video: {video_time:.2f} s | "
            f"Frame: {self.frame}/{self.frame_count - 1} | Speed: {self.speed:.2f}×")
        self.fig.canvas.draw_idle()

    def advance_frame(self):
        if not self.playing:
            return
        # One timer tick represents ~33 ms wall time; speed controls video time advanced.
        delta = max(1, round(self.video_fps * self.speed * 0.033))
        next_frame = self.frame + delta
        if next_frame >= self.frame_count:
            self.pause(None)
            next_frame = self.frame_count - 1
        self.slider.set_val(next_frame)

    def play(self, _):
        if not self.playing:
            self.playing = True
            self.timer.start()

    def pause(self, _):
        self.playing = False
        self.timer.stop()

    def reset(self, _):
        self.pause(None)
        self.slider.set_val(0)

    def step_back(self, _):
        self.pause(None)
        self.slider.set_val(max(0, self.frame - 1))

    def step_forward(self, _):
        self.pause(None)
        self.slider.set_val(min(self.frame_count - 1, self.frame + 1))

    def slower(self, _):
        self.speed = max(0.25, self.speed - 0.25)
        self.update(self.frame)

    def faster(self, _):
        self.speed = min(8.0, self.speed + 0.25)
        self.update(self.frame)

    def close(self, _):
        self.pause(None)
        self.cap.release()


def main():
    for path in [VIDEO_PATH, MOVEMENT_PATH, KEYPOINTS_PATH]:
        if not Path(path).is_file():
            raise FileNotFoundError(f"Edit CONFIG; file not found: {path}")
    viewer = VideoWMSViewer(VIDEO_PATH, MOVEMENT_PATH, KEYPOINTS_PATH,
                            first_keypoint_frame=DEFAULT_FIRST_KEYPOINT_FRAME)
    plt.show()
    return viewer


if __name__ == "__main__":
    main()
