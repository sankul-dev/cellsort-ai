"""Project-wide constants. Change thresholds here, nowhere else."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODEL_PATH = ROOT / "models" / "soh_model.joblib"
FIG_DIR = ROOT / "reports" / "figures"

RATED_CAPACITY_AH = 2.0      # NASA PCoE 18650 cells are rated 2 Ah
QUICK_WINDOW_S = 120         # we only look at the first 120 s of load
LOAD_CURRENT_THRESHOLD_A = 0.5  # |I| above this means the load is on

# Grade thresholds (SoH in %)
GRADE_A_MIN = 80.0
GRADE_B_MIN = 70.0

# Safety thresholds
MAX_SAFE_TEMP_C = 45.0
MIN_SAFE_VOLTAGE_V = 2.5

FEATURES = [
    "ambient_temp",
    "load_current",
    "v_rest",
    "r_dc",
    "v_10",
    "v_60",
    "v_120",
    "sag_10_120",
    "temp_start",
    "temp_rise_120",
    "re",
    "rct",
]
