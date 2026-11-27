"""Shared paths and constants for the ETL module (person 2). Schema: docs/data_schema.md."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CCTV_INFO_CSV = ROOT / "cctv" / "cctv_info.csv"
IMAGES_DIR = ROOT / "cctv" / "cctv_images" / "cctv_images"

PROCESSED_DIR = ROOT / "data" / "processed"
MOCK_DIR = ROOT / "data" / "mock"

IMAGE_MANIFEST_CSV = PROCESSED_DIR / "image_manifest.csv"
IMAGE_QUALITY_CSV = PROCESSED_DIR / "image_quality_by_camera.csv"
CAMERAS_CLEAN_CSV = PROCESSED_DIR / "cameras_clean.csv"
# Produced by person 1 (YOLO). Put the real file here; --mock uses MOCK_DIR instead.
VEHICLE_FEATURES_CSV = PROCESSED_DIR / "vehicle_features.csv"
MOCK_VEHICLE_FEATURES_CSV = MOCK_DIR / "vehicle_features.csv"
# Produced by person 3 (scraping/). Optional: n_routes is left empty if it is missing.
CAMERA_ROUTE_MAPPING_CSV = PROCESSED_DIR / "camera_route_mapping.csv"
CLEANED_DATASET_CSV = PROCESSED_DIR / "cleaned_dataset.csv"

CSV_ENCODING = "utf-8-sig"
BIN_MINUTES = 10
GAP_MINUTES = 20           # consecutive images further apart than this = a gap
MAX_IMPUTE_BINS = 3        # fill gaps of at most 3 bins (30 min) by interpolation
COUNT_COLS = ["n_car", "n_motorcycle", "n_bus", "n_truck", "n_total"]

# BMA's collector only captures 06:00-21:00 each day (no night images at all). Bins run
# 06:00 ... 20:50; the few captures at 21:00-21:01 (about half the camera-days) fall outside.
COLLECTION_START_HOUR = 6
COLLECTION_END_HOUR = 21


def study_bins(first_day, last_day):
    """Every 10-minute bin inside the daily collection window, for each day in [first_day, last_day]."""
    import pandas as pd
    days = pd.date_range(pd.Timestamp(first_day).floor("D"), pd.Timestamp(last_day).floor("D"), freq="D")
    per_day = pd.timedelta_range(f"{COLLECTION_START_HOUR}h", f"{COLLECTION_END_HOUR}h",
                                 freq=f"{BIN_MINUTES}min", closed="left")
    return pd.DatetimeIndex([d + o for d in days for o in per_day])


# (name, start hour inclusive, end hour exclusive); anything else is "night"
TIME_PERIODS = [
    ("morning_peak", 7, 9),
    ("midday", 9, 16),
    ("evening_peak", 16, 19),
    ("evening", 19, 22),
]
RUSH_PERIODS = {"morning_peak", "evening_peak"}

# Bangkok bounding box for coordinate sanity checks
LAT_RANGE = (13.4, 14.2)
LON_RANGE = (100.2, 101.0)
