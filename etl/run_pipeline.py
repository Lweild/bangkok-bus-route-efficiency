"""Run the whole person-2 ETL in order, stopping at the first failing step.

  python etl/run_pipeline.py           real data: needs cctv/cctv_images/ and
                                       data/processed/vehicle_features.csv (person 1)
  python etl/run_pipeline.py --mock    synthetic manifest + features in data/mock/
                                       (output: data/mock/cleaned_dataset.csv)

Steps
  1. build_image_manifest   images folder -> image_manifest.csv (+ quality per camera)
  2. clean_cameras          cctv_info.csv -> cameras_clean.csv
  3. build_cleaned_dataset  manifest + vehicle_features + cameras -> cleaned_dataset.csv
  4. validate               schema and consistency checks
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from config import (
    CAMERAS_CLEAN_CSV, CLEANED_DATASET_CSV, IMAGE_MANIFEST_CSV, IMAGES_DIR, MOCK_DIR, VEHICLE_FEATURES_CSV,
)

HERE = Path(__file__).resolve().parent


def run(step: str, *args) -> None:
    print(f"\n=== {step} {' '.join(map(str, args))}")
    t = time.time()
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    r = subprocess.run([sys.executable, str(HERE / f"{step}.py"), *map(str, args)], cwd=HERE, env=env)
    if r.returncode:
        raise SystemExit(f"step {step} failed (exit {r.returncode})")
    print(f"--- {step} done in {time.time() - t:.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true", help="use synthetic data in data/mock/")
    args = ap.parse_args()

    if args.mock:
        manifest, features, out = MOCK_DIR / "image_manifest.csv", MOCK_DIR / "vehicle_features.csv", MOCK_DIR / "cleaned_dataset.csv"
        run("make_mock_data")
    else:
        manifest, features, out = IMAGE_MANIFEST_CSV, VEHICLE_FEATURES_CSV, CLEANED_DATASET_CSV
        if not IMAGES_DIR.is_dir():
            raise SystemExit(f"images not found at {IMAGES_DIR} (download from Drive, or use --mock)")
        if not VEHICLE_FEATURES_CSV.exists():
            raise SystemExit(f"{VEHICLE_FEATURES_CSV} not found (person 1's YOLO output), or use --mock")
        run("build_image_manifest")

    run("clean_cameras")
    run("build_cleaned_dataset", "--manifest", manifest, "--features", features,
        "--cameras", CAMERAS_CLEAN_CSV, "--out", out)
    run("validate", "--dataset", out, "--features", features, "--cameras", CAMERAS_CLEAN_CSV)
    print(f"\nPIPELINE OK -> {out}")


if __name__ == "__main__":
    main()
