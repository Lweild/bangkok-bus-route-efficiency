"""ETL step 4: check the outputs against docs/data_schema.md. Exits 1 if any check fails.

Usage: python etl/validate.py [--dataset data/processed/cleaned_dataset.csv] [--features ...]
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

from build_cleaned_dataset import OUT_COLS
from config import BIN_MINUTES, COLLECTION_END_HOUR, COLLECTION_START_HOUR, CAMERAS_CLEAN_CSV, CLEANED_DATASET_CSV, COUNT_COLS, VEHICLE_FEATURES_CSV

FEATURE_COLS = ["image_id", "camera_id", "timestamp", "n_car", "n_motorcycle", "n_bus", "n_truck",
                "n_total", "occupancy_ratio", "mean_confidence", "is_readable", "model_version"]


class Checker:
    def __init__(self, name: str):
        self.name, self.failed = name, 0

    def check(self, ok: bool, msg: str) -> None:
        print(f"  [{'ok' if ok else 'FAIL'}] {msg}")
        self.failed += not ok


def validate_features(path: Path) -> int:
    c = Checker(path.name)
    print(f"{path}")
    f = pd.read_csv(path)
    lacking = sorted(set(FEATURE_COLS) - set(f.columns))
    c.check(not lacking, f"required columns present{f' (missing {lacking})' if lacking else ''}")
    if c.failed:
        return c.failed
    c.check(f["image_id"].is_unique, "image_id unique")
    readable = f["is_readable"].eq(True)
    c.check(f.loc[readable, COUNT_COLS + ["occupancy_ratio"]].notna().all().all(),
            "readable images have counts and occupancy")
    c.check((f.loc[readable, COUNT_COLS] >= 0).all().all(), "readable counts >= 0")
    c.check((f.loc[readable, "n_total"] ==
             f.loc[readable, ["n_car", "n_motorcycle", "n_bus", "n_truck"]].sum(axis=1)).all(),
            "readable n_total = sum of classes")
    c.check(f.loc[~readable, COUNT_COLS + ["occupancy_ratio"]].isna().all().all(),
            "unreadable images have empty counts and occupancy")
    c.check(f["occupancy_ratio"].dropna().between(0, 1).all(), "occupancy_ratio in [0, 1]")
    return c.failed


def validate_dataset(path: Path, cameras: Path) -> int:
    c = Checker(path.name)
    print(f"{path}")
    d = pd.read_csv(path, parse_dates=["time_bin"])
    c.check(list(d.columns) == OUT_COLS, "columns match schema (names and order)")
    c.check(not d.duplicated(["camera_id", "time_bin"]).any(), "(camera_id, time_bin) unique")
    n_cam, n_bin = d["camera_id"].nunique(), d["time_bin"].nunique()
    c.check(len(d) == n_cam * n_bin, f"full grid: {len(d):,} = {n_cam} cameras x {n_bin} bins")
    c.check((d["time_bin"].dt.minute % BIN_MINUTES == 0).all() and (d["time_bin"].dt.second == 0).all(),
            f"time_bin aligned to {BIN_MINUTES} min")
    h = d["time_bin"].dt.hour
    c.check(h.between(COLLECTION_START_HOUR, COLLECTION_END_HOUR - 1).all(),
            f"time_bin inside the {COLLECTION_START_HOUR:02d}:00-{COLLECTION_END_HOUR:02d}:00 collection window")
    cam_ids = set(pd.read_csv(cameras)["camera_id"])
    c.check(set(d["camera_id"]) == cam_ids, "every camera in cameras_clean is present")

    has = d["n_total"].notna()
    c.check((d.loc[has, COUNT_COLS] >= 0).all().all(), "counts >= 0")
    c.check((d.loc[has, "n_total"] == d.loc[has, ["n_car", "n_motorcycle", "n_bus", "n_truck"]].sum(axis=1)).all(),
            "n_total = sum of classes")
    c.check(d["occupancy_ratio"].dropna().between(0, 1).all(), "occupancy_ratio in [0, 1]")
    c.check(d.loc[d["is_missing"] & ~d["is_imputed"], "n_total"].isna().all(), "missing & not imputed -> NaN")
    c.check(d.loc[d["is_readable"], "n_total"].notna().all(), "readable -> has counts")
    c.check(not (d["is_imputed"] & d["is_readable"]).any(), "imputed rows are never readable rows")
    c.check(d["density_level"].dropna().isin(["low", "medium", "high"]).all(), "density_level values")
    c.check(d["hour"].between(0, 23).all() and d["day_of_week"].between(0, 6).all(), "hour / day_of_week ranges")
    c.check(d[["latitude", "longitude", "location_label"]].notna().all().all(), "camera metadata joined")
    print(f"  coverage: {d['n_total'].notna().mean():.1%} of bins have counts "
          f"({d['is_imputed'].mean():.1%} imputed)")
    return c.failed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, default=CLEANED_DATASET_CSV)
    ap.add_argument("--features", type=Path, default=VEHICLE_FEATURES_CSV)
    ap.add_argument("--cameras", type=Path, default=CAMERAS_CLEAN_CSV)
    args = ap.parse_args()
    failed = validate_features(args.features) + validate_dataset(args.dataset, args.cameras)
    print("ALL CHECKS PASSED" if not failed else f"{failed} CHECK(S) FAILED")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
