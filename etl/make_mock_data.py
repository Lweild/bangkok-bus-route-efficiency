"""DEV ONLY: fake vehicle_features (and, if no real manifest exists, a fake image_manifest) so the ETL can run before person 1 delivers.

Writes to data/mock/ (never to data/processed/). The numbers are fake: a rush-hour shaped daily
profile, quieter weekends, Poisson counts, some unreadable night frames, some missing images and
a few longer camera outages, so every branch of the cleaning code gets exercised.

Usage: python etl/make_mock_data.py [--seed 42]
"""
import argparse

import numpy as np
import pandas as pd

from config import CCTV_INFO_CSV, CSV_ENCODING, IMAGE_MANIFEST_CSV, MOCK_DIR, study_bins

START, END = "2026-08-25 00:00", "2026-08-31 23:50"
CLASS_SHARE = {"n_car": 0.55, "n_motorcycle": 0.30, "n_bus": 0.05, "n_truck": 0.10}


def hourly_profile(hour: np.ndarray) -> np.ndarray:
    """Relative traffic level by fractional hour: night low, peaks around 08:00 and 17:30."""
    return (0.15 + 0.6 * np.exp(-((hour - 8) ** 2) / 2) + 0.7 * np.exp(-((hour - 17.5) ** 2) / 3)
            + 0.35 * ((hour > 9) & (hour < 21)))


def make(seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    cams = pd.read_csv(CCTV_INFO_CSV, usecols=["camera_id"])["camera_id"].to_numpy()
    bins = study_bins(START, END)

    man_rows, feat_rows = [], []
    for cam in cams:
        offset = int(rng.integers(20, 560))  # each camera fires at its own second within the bin
        ts = bins + pd.Timedelta(seconds=offset) + pd.to_timedelta(rng.integers(-20, 20, len(bins)), unit="s")
        keep = rng.random(len(bins)) > 0.02  # ~2% single missing images
        if rng.random() < 0.15:  # some cameras have one long outage
            s = int(rng.integers(0, len(bins) - 40))
            keep[s:s + int(rng.integers(4, 40))] = False
        ts = ts[keep]
        hour = ts.hour + ts.minute / 60
        level = rng.uniform(15, 60) * hourly_profile(hour.to_numpy()) * np.where(ts.dayofweek >= 5, 0.75, 1.0)
        unreadable = (rng.random(len(ts)) < np.where((hour < 5) | (hour > 23), 0.10, 0.01))

        for t, lv, bad in zip(ts, level, unreadable):
            iid = f"{cam}_{t:%Y%m%d_%H%M%S}"
            man_rows.append({"image_id": iid, "camera_id": cam, "timestamp": t,
                             "image_path": f"{cam}/{iid}.jpg", "file_size_bytes": 50_000,
                             "is_valid_file": True, "issue": ""})
            counts = {k: int(rng.poisson(lv * s)) for k, s in CLASS_SHARE.items()}
            if bad:
                counts = {k: 0 for k in counts}
            total = sum(counts.values())
            feat_rows.append({"image_id": iid, "camera_id": cam, "timestamp": t, **counts,
                              "n_total": total,
                              "occupancy_ratio": round(min(1.0, total / 120 + rng.normal(0, 0.02)) if not bad else 0, 3),
                              "mean_confidence": round(rng.uniform(0.45, 0.8), 3) if total else None,
                              "is_readable": not bad, "model_version": "MOCK"})
    feat = pd.DataFrame(feat_rows)
    feat["occupancy_ratio"] = feat["occupancy_ratio"].clip(lower=0)
    return pd.DataFrame(man_rows), feat


def features_for_real_manifest(man: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Fake YOLO rows for the REAL valid images (real timestamps and gaps, fake counts)."""
    rng = np.random.default_rng(seed)
    v = man[man["is_valid_file"]].copy()
    v["timestamp"] = pd.to_datetime(v["timestamp"])
    base = v["camera_id"].map({c: rng.uniform(15, 60) for c in v["camera_id"].unique()})
    hour = v["timestamp"].dt.hour + v["timestamp"].dt.minute / 60
    level = base * hourly_profile(hour.to_numpy()) * np.where(v["timestamp"].dt.dayofweek >= 5, 0.75, 1.0)
    bad = rng.random(len(v)) < 0.01
    for k, s in CLASS_SHARE.items():
        v[k] = np.where(bad, 0, rng.poisson(level * s))
    v["n_total"] = v[list(CLASS_SHARE)].sum(axis=1)
    v["occupancy_ratio"] = np.where(bad, 0, (v["n_total"] / 120 + rng.normal(0, 0.02, len(v))).clip(0, 1)).round(3)
    v["mean_confidence"] = np.where(v["n_total"] > 0, rng.uniform(0.45, 0.8, len(v)).round(3), np.nan)
    v["is_readable"], v["model_version"] = ~bad, "MOCK"
    return v[["image_id", "camera_id", "timestamp", *CLASS_SHARE, "n_total", "occupancy_ratio",
              "mean_confidence", "is_readable", "model_version"]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--synthetic-manifest", action="store_true",
                    help="fake the image list too, even if the real image_manifest.csv exists")
    args = ap.parse_args()
    MOCK_DIR.mkdir(parents=True, exist_ok=True)
    if IMAGE_MANIFEST_CSV.exists() and not args.synthetic_manifest:
        man = pd.read_csv(IMAGE_MANIFEST_CSV)
        feat = features_for_real_manifest(man, args.seed)
        print("using the REAL image manifest; only the YOLO numbers are fake")
    else:
        man, feat = make(args.seed)
    man.to_csv(MOCK_DIR / "image_manifest.csv", index=False, encoding=CSV_ENCODING)
    feat.to_csv(MOCK_DIR / "vehicle_features.csv", index=False, encoding=CSV_ENCODING)
    print(f"mock: {len(man):,} images, {man['camera_id'].nunique()} cameras -> {MOCK_DIR}")


if __name__ == "__main__":
    main()
