"""Resolve video and keypoint filenames for a dyad using the video catalog."""

import json
from pathlib import Path

from config.paths import CONFIG_DIR

VIDEO_INFO_PATH = CONFIG_DIR / "video_info.json"


def _get_file_path(dyad_number: int, folder_path: str, field: str, extension: str) -> str:
    folder = Path(folder_path)
    if not folder.is_dir():
        raise FileNotFoundError(f"Data directory not found: {folder}")

    with VIDEO_INFO_PATH.open(encoding="utf-8") as catalog:
        videos = json.load(catalog)

    entry = next((video for video in videos if str(video["id"]) == str(dyad_number)), None)
    if entry is None:
        raise KeyError(f"Dyad {dyad_number} was not found in the video catalog")
    if not entry.get(field):
        raise KeyError(f"Dyad {dyad_number} has no {field} entry in the video catalog")

    path = folder / f"{entry[field]}.{extension}"
    if not path.is_file():
        raise FileNotFoundError(f"Data file not found: {path}")
    return str(path)


def get_video_file_path(dyad_number: int, folder_path: str) -> str:
    return _get_file_path(dyad_number, folder_path, "video_name", "mp4")


def get_mat_file_path(dyad_number: int, folder_path: str) -> str:
    keypoint_type = input("Enter keypoint type (2D or 3D): ").strip().upper()
    if keypoint_type not in {"2D", "3D"}:
        raise AttributeError("Keypoint type must be 2D or 3D")
    return _get_file_path(dyad_number, folder_path, f"{keypoint_type} Keypoints", "mat")
