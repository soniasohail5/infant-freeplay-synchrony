"""Shared defaults for the video and skeleton viewers."""

from config.paths import DV_VIDEO_DIR, EXTRACTED_2D_DIR, PROCESSED_2D_DIR

DEFAULT_DYAD_NUMBER = 25
DEFAULT_DYAD_STEM = f"3HYPER.{DEFAULT_DYAD_NUMBER:03d} FREEPLAY DV"
VIDEO_PATH = f"{DV_VIDEO_DIR}/{DEFAULT_DYAD_STEM}.mp4"
MOVEMENT_PATH = f"{PROCESSED_2D_DIR}/{DEFAULT_DYAD_STEM} PROCESSED 2D Keypoints.mat"
KEYPOINTS_PATH = f"{EXTRACTED_2D_DIR}/{DEFAULT_DYAD_STEM} EXTRACTED 2D Keypoints.mat"
DEFAULT_DYAD_SIGNAL_FS = 27.49
# The dyad 25 MAT export starts at frame0001.
DEFAULT_FIRST_KEYPOINT_FRAME = 1
INITIAL_INFANT_JOINT = "Neck"
INITIAL_PARENT_JOINT = "Right Elbow"

FFMPEG_PATH = "/mnt/c/ffmpeg/bin/ffmpeg.exe"
JOINT_EDGES = [
    (1, 4), (1, 0), (2, 5), (2, 0), (3, 6), (3, 0),
    (4, 7), (5, 8), (6, 9), (7, 10), (8, 11), (9, 12),
    (9, 13), (9, 14), (12, 15), (13, 16), (14, 17),
    (16, 18), (17, 19), (18, 20), (19, 21), (20, 22), (21, 23),
]
