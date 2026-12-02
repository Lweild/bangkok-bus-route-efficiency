"""ETL step 3: merge manifest + YOLO features + camera metadata -> cleaned_dataset.csv.

Grain: one row per (camera_id, time_bin), for EVERY 10-minute bin of the study period and every
camera, so gaps are explicit rows (is_missing=True) instead of silently absent.

Steps
  1. Keep valid image files only; join YOLO features on image_id (inner on valid, left for checks).
  2. Assign each image to its 10-minute bin. If a bin has >1 image, keep the readable one
     closest to the bin start.
  3. Build the full camera x bin grid and left-join the images onto it.
  4. Unreadable frames -> counts set to NaN (a black frame is not "0 cars").
  5. Impute short gaps (<= MAX_IMPUTE_BINS consecutive NaN bins) by linear
     interpolation within each camera and day; flag is_imputed. Longer gaps stay NaN.
  6. Time features (date, hour, day_of_week, is_weekend, time_period, is_rush_hour).
  7. density_level = tertile of occupancy_ratio WITHIN each camera (cameras differ in framing,
     so a global threshold would mostly measure the camera angle).
  8. Camera metadata (location_label, lat/lon, n_routes) from cameras_clean.csv.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    BIN_MINUTES, CAMERAS_CLEAN_CSV, COLLECTION_END_HOUR, COLLECTION_START_HOUR, study_bins, CLEANED_DATASET_CSV, COUNT_COLS, CSV_ENCODING,
    IMAGE_MANIFEST_CSV, MAX_IMPUTE_BINS, RUSH_PERIODS, TIME_PERIODS, VEHICLE_FEATURES_CSV,
)

VALUE_COLS = COUNT_COLS + ["occupancy_ratio"]
FREQ = f"{BIN_MINUTES}min"
OUT_COLS = [
    "camera_id", "time_bin", "image_id", "date", "hour", "day_of_week", "day_name", "is_weekend",
    "time_period", "is_rush_hour", *COUNT_COLS, "occupancy_ratio", "density_level",
    "latitude", "longitude", "location_label", "n_routes", "is_missing", "is_readable", "is_imputed",
]


def load_images(manifest_csv: Path, features_csv: Path) -> pd.DataFrame:
    man = pd.read_csv(manifest_csv, parse_dates=["timestamp"])
    man = man[man["is_valid_file"]]
    feat = pd.read_csv(features_csv)
    feat = feat[["image_id", *VALUE_COLS, "is_readable"]]

    if feat["image_id"].duplicated().any():
        raise ValueError("vehicle_features.csv has duplicate image_id")
    missing = set(man["image_id"]) - set(feat["image_id"])
    if missing:
        print(f"  ! {len(missing):,} valid images have no YOLO row (treated as unreadable)")
    extra = set(feat["image_id"]) - set(man["image_id"])
    if extra:
        print(f"  ! {len(extra):,} YOLO rows match no valid image (dropped)")

    df = man[["image_id", "camera_id", "timestamp"]].merge(feat, on="image_id", how="left")
    df["is_readable"] = df["is_readable"].eq(True)
    df["time_bin"] = df["timestamp"].dt.floor(FREQ)

    # one image per bin: readable first, then closest to bin start
    df["_offset"] = (df["timestamp"] - df["time_bin"]).dt.total_seconds()
    df = df.sort_values(["camera_id", "time_bin", "is_readable", "_offset"],
                        ascending=[True, True, False, True])
    n_before = len(df)
    df = df.drop_duplicates(["camera_id", "time_bin"], keep="first").drop(columns="_offset")
    if n_before != len(df):
        print(f"  {n_before - len(df):,} extra images in already-filled bins dropped")
    return df


def full_grid(df: pd.DataFrame, camera_ids) -> pd.DataFrame:
    bins = study_bins(df["time_bin"].min(), df["time_bin"].max())
    outside = ~df["time_bin"].isin(bins)
    if outside.any():
        print(f"  {outside.sum():,} images outside the {COLLECTION_START_HOUR:02d}:00-{COLLECTION_END_HOUR:02d}:00 window dropped")
        df = df[~outside]
    grid = pd.MultiIndex.from_product([sorted(camera_ids), bins], names=["camera_id", "time_bin"]).to_frame(index=False)
    out = grid.merge(df.drop(columns="timestamp"), on=["camera_id", "time_bin"], how="left")
    out["is_missing"] = out["image_id"].isna()
    out["is_readable"] = out["is_readable"].eq(True)
    out.loc[~out["is_readable"], VALUE_COLS] = np.nan
    return out


def short_gap_mask(s: pd.Series, max_len: int) -> pd.Series:
    """True for NaN positions that sit in a run of <= max_len NaNs with values on both sides."""
    isna = s.isna()
    run_id = (isna != isna.shift()).cumsum()
    run_len = isna.groupby(run_id).transform("size")
    has_before = s.ffill().notna()
    has_after = s.bfill().notna()
    return isna & (run_len <= max_len) & has_before & has_after


def impute(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["camera_id", "time_bin"]).reset_index(drop=True)
    df["is_imputed"] = False
    # The grid omits overnight hours, so grouping by day prevents a 20:50 value
    # from being used to fill a missing 06:00 value on the following day.
    for _, idx in df.groupby(["camera_id", df["time_bin"].dt.date]).groups.items():
        g = df.loc[idx]
        mask = short_gap_mask(g["n_total"], MAX_IMPUTE_BINS)
        if not mask.any():
            continue
        filled = g[VALUE_COLS].interpolate(method="linear", limit_area="inside")
        df.loc[mask[mask].index, VALUE_COLS] = filled.loc[mask]
        df.loc[mask[mask].index, "is_imputed"] = True
    df[COUNT_COLS] = df[COUNT_COLS].round().astype("Int64")
    # keep n_total consistent with the rounded class counts
    df["n_total"] = df[["n_car", "n_motorcycle", "n_bus", "n_truck"]].sum(axis=1, min_count=4).astype("Int64")
    df["occupancy_ratio"] = df["occupancy_ratio"].round(3)
    return df


def time_period(hour: pd.Series) -> pd.Series:
    out = pd.Series("night", index=hour.index)
    for name, lo, hi in TIME_PERIODS:
        out[(hour >= lo) & (hour < hi)] = name
    return out


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    t = df["time_bin"]
    df["date"] = t.dt.date
    df["hour"] = t.dt.hour
    df["day_of_week"] = t.dt.dayofweek
    df["day_name"] = t.dt.strftime("%a")
    df["is_weekend"] = df["day_of_week"] >= 5
    df["time_period"] = time_period(df["hour"])
    df["is_rush_hour"] = df["time_period"].isin(RUSH_PERIODS)
    return df


def add_density_level(df: pd.DataFrame) -> pd.DataFrame:
    pct = df.groupby("camera_id")["occupancy_ratio"].rank(pct=True)
    df["density_level"] = pd.cut(pct, [0, 1 / 3, 2 / 3, 1], labels=["low", "medium", "high"],
                                 include_lowest=True).astype("string")
    return df


def build(manifest_csv: Path, features_csv: Path, cameras_csv: Path) -> pd.DataFrame:
    cams = pd.read_csv(cameras_csv)
    imgs = load_images(manifest_csv, features_csv)
    unknown = set(imgs["camera_id"]) - set(cams["camera_id"])
    if unknown:
        raise ValueError(f"images from cameras not in cctv_info: {sorted(unknown)}")
    df = full_grid(imgs, cams["camera_id"])
    df = impute(df)
    df = add_time_features(df)
    df = add_density_level(df)
    df = df.merge(cams[["camera_id", "latitude", "longitude", "location_label", "n_routes"]],
                  on="camera_id", how="left")
    return df[OUT_COLS]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=IMAGE_MANIFEST_CSV)
    ap.add_argument("--features", type=Path, default=VEHICLE_FEATURES_CSV)
    ap.add_argument("--cameras", type=Path, default=CAMERAS_CLEAN_CSV)
    ap.add_argument("--out", type=Path, default=CLEANED_DATASET_CSV)
    args = ap.parse_args()
    for p in (args.manifest, args.features, args.cameras):
        if not p.exists():
            raise SystemExit(f"missing input: {p}")

    df = build(args.manifest, args.features, args.cameras)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False, encoding=CSV_ENCODING)

    n = len(df)
    print(f"{n:,} rows = {df['camera_id'].nunique()} cameras x {df['time_bin'].nunique()} bins "
          f"({df['time_bin'].min()} -> {df['time_bin'].max()})")
    print(f"missing {df['is_missing'].mean():.1%}, unreadable {(~df['is_missing'] & ~df['is_readable']).mean():.1%}, "
          f"imputed {df['is_imputed'].mean():.1%}, still NaN {df['n_total'].isna().mean():.1%}")
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
