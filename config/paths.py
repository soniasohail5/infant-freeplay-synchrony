"""Locations of configuration and generated files within the repository."""

from pathlib import Path

CONFIG_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = CONFIG_DIR.parent / "outputs"
DATA_GAPS_DIR = OUTPUTS_DIR / "data_gaps"
INTERPOLATION_MODEL_DIR = OUTPUTS_DIR / "interpolation_model"
IMAGES_DIR = OUTPUTS_DIR / "images"
