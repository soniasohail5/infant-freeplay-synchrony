"""Locations of configuration and generated files within the repository."""

from pathlib import Path

CONFIG_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = CONFIG_DIR.parent / "outputs"
DATA_GAPS_DIR = OUTPUTS_DIR / "data_gaps"
INTERPOLATION_MODEL_DIR = OUTPUTS_DIR / "interpolation_model"
IMAGES_DIR = OUTPUTS_DIR / "images"

VIDEO_INFO_PATH = CONFIG_DIR / "video_info.json"
SWAPPING_LOG_PATH = CONFIG_DIR / "3HYPER Joint Keypoint Label Swapping Log.csv"

METRABS_ROOT = "/mnt/c/3HYPER FREEPLAY DV METRABS"
KEYPOINTS_ROOT = f"{METRABS_ROOT}/MATLAB Keypoints 2"
EXTRACTED_2D_DIR = f"{KEYPOINTS_ROOT}/2D Keypoints"
EXTRACTED_3D_DIR = f"{KEYPOINTS_ROOT}/3D Keypoints"
SWAPPED_2D_DIR = f"{KEYPOINTS_ROOT}/2D Keypoints Swapped"
# Preserve the spelling used by existing processed-file consumers.
PROCESSED_2D_DIR = "/mnt/c/3HYPER FREEPLAY DV METRABs/MATLAB Keypoints 2/2D Keypoints Processed"
DV_VIDEO_DIR = "/mnt/e/IN-PERSON EXPERIMENT RECORDINGS/3HYPER FREEPLAY/3HYPER DV FREEPLAY"

JOINT_CONNECTIONS_DIR = "/mnt/c/metrabs joint connections"
JOINT_EDGES_PATH = f"{JOINT_CONNECTIONS_DIR}/joint_edges.txt"
JOINT_NAMES_PATH = f"{JOINT_CONNECTIONS_DIR}/joint_names_2.txt"
