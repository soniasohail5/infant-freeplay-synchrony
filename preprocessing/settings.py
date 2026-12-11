"""Settings shared by extraction, interpolation, and quality-control reports."""

from config.paths import DATA_GAPS_DIR, INTERPOLATION_MODEL_DIR, METRABS_ROOT

METRABS_MODEL_URL = "https://bit.ly/metrabs_l"
FRAME_EXPORT_PREFIX = "3HYPER.0"
PROCESSED_FRAMES_DIR = f"{METRABS_ROOT}/Processed Data 2"
TEST_FRAMES_DIR = f"{METRABS_ROOT}/Processed Data/Test"

GAP_THRESHOLD_FRAMES = 12
MEDIAN_FILTER_WINDOW = 30
BASE_EXCLUDED_DYADS = (57, 76, 78, 112)

GAP_WORKBOOK = DATA_GAPS_DIR / "3HYPER Joint Keypoint Missing Data Gap MasterFile 5.xlsx"
GAP_INFANT_SHEET = "Gap (Infant)"
GAP_PARENT_SHEET = "Gap (Parent)"
GAP_DURATION_COLUMN = "Gap Duration (Frames)"
DYAD_NUMBER_COLUMN = "Dyad Number"

INTERPOLATION_SUMMARY_WORKBOOK = INTERPOLATION_MODEL_DIR / "interpolation_model_summary.xlsx"
INTERPOLATION_SUMMARY_INFANT_SHEET = "Infant"
INTERPOLATION_SUMMARY_PARENT_SHEET = "Parent"
INTERPOLATION_THRESHOLD_WORKBOOK = INTERPOLATION_MODEL_DIR / "interpolation_data_loss_head.xlsx"
AGGREGATED_INFANT_SHEET = "Aggregated Summary (Infant)"
AGGREGATED_PARENT_SHEET = "Aggregated Summary (Parent)"
THRESHOLD_SWEEP_STOP = 31  # Exclusive upper limit for both exploratory sweeps.

FIGURE_DPI = 150
INFANT_COLOR = "#2196F3"
PARENT_COLOR = "#F44336"
THRESHOLD_COLOR = "#333333"
