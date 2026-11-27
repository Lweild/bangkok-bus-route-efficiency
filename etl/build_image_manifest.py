"""ETL step 1 (person 2): index and quality-check every CCTV image.

For each file: parse camera/time from the name, decode a 1/4-scale grayscale copy (fast, runs on all
CPU cores) and flag files that should not go to YOLO:
  zero_bytes, truncated, unreadable    broken files
  blank_image                          near-uniform frame (BMA serves a 400x266 all-white PNG,
                                       named .jpg, when a camera has no picture)
  duplicate                            same camera + timestamp twice
  frozen_frame                         byte-identical to an earlier frame of the same camera
  unparseable_name, camera_mismatch    file name problems
Every file from bmta's server ends with ~600 B of HTML after the JPEG; that trailer is ignored.

Outputs (schema: docs/data_schema.md section 1)
  data/processed/image_manifest.csv          one row per image file
  data/processed/image_quality_by_camera.csv one row per camera: counts, coverage, gaps

File name: <camera_id>_<location>_<location_detail>_<YYYYMMDD>_<HHMMSS>.jpg
Location fields may contain "_", so parse from the right.

Usage (from repo root):
  python etl/build_image_manifest.py [--images-dir cctv/cctv_images/cctv_images]
"""
import argparse
import hashlib
import io
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from config import BIN_MINUTES as EXPECTED_INTERVAL_MIN
from config import CSV_ENCODING, GAP_MINUTES as GAP_MIN
from config import IMAGES_DIR as DEFAULT_IMAGES_DIR
from config import PROCESSED_DIR as OUT_DIR
from config import study_bins

BLANK_STD = 3.0      # grayscale std below this = uniform frame (white/black/grey placeholder)
NEAR_DUP_BITS = 4    # dhash distance <= this to the previous frame counts as "near duplicate"
MANIFEST_COLS = ["image_id", "camera_id", "timestamp", "image_path", "file_size_bytes",
                 "image_format", "width", "height", "mean_brightness", "std_brightness",
                 "content_md5", "dhash", "dhash_dist_prev", "is_valid_file", "issue"]


JPEG_END = b"\xff\xd9"
TRAILER_MAX = 4096  # BMA's server appends ~600 B of HTML (show.aspx form) after every image


def dhash(gray: Image.Image) -> str:
    """64-bit difference hash: near-identical frames get hashes a few bits apart."""
    a = np.asarray(gray.resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return f"{int(''.join('1' if b else '0' for b in bits), 2):016x}"


def analyze(path: str) -> dict:
    """Open one file and measure it. Never raises: problems go into `issue`."""
    out = {"issue": "", "image_format": None, "width": None, "height": None,
           "mean_brightness": None, "std_brightness": None, "content_md5": None, "dhash": None}
    data = open(path, "rb").read()
    if not data:
        out["issue"] = "zero_bytes"
        return out
    if data[:2] == b"\xff\xd8":
        end = data.rfind(JPEG_END)
        if end < 0 or len(data) - end - 2 > TRAILER_MAX:
            out["issue"] = "truncated"
            return out
        payload = data[:end + 2]  # drop the HTML trailer: it embeds a timestamp
    else:
        payload = data
    out["content_md5"] = hashlib.md5(payload).hexdigest()
    try:
        im = Image.open(io.BytesIO(payload))
        out["image_format"], (out["width"], out["height"]) = im.format, im.size
        im.draft("L", (im.size[0] // 4, im.size[1] // 4))  # fast JPEG decode at 1/4 scale
        gray = im.convert("L")
    except Exception:
        out["issue"] = "unreadable"
        return out
    a = np.asarray(gray, dtype=np.float32)
    out["mean_brightness"], out["std_brightness"] = round(float(a.mean()), 1), round(float(a.std()), 2)
    out["dhash"] = dhash(gray)
    if out["std_brightness"] < BLANK_STD:
        out["issue"] = "blank_image"
    return out


def parse_name(stem: str) -> tuple[int, datetime] | None:
    parts = stem.rsplit("_", 2)
    if len(parts) != 3:
        return None
    prefix, date, time = parts
    try:
        cam = int(prefix.split("_", 1)[0])
        ts = datetime.strptime(date + time, "%Y%m%d%H%M%S")
    except ValueError:
        return None
    return cam, ts


def list_files(images_dir: Path) -> list[dict]:
    rows = []
    for cam_dir in sorted(os.scandir(images_dir), key=lambda e: e.name):
        if not cam_dir.is_dir():
            continue
        for e in os.scandir(cam_dir.path):
            if not e.is_file() or not e.name.lower().endswith((".jpg", ".jpeg")):
                continue
            parsed = parse_name(Path(e.name).stem)
            cam, ts = parsed if parsed else (None, None)
            issue = ("unparseable_name" if parsed is None
                     else "camera_mismatch" if str(cam) != cam_dir.name else "")
            rows.append({"image_id": f"{cam}_{ts:%Y%m%d_%H%M%S}" if parsed else None,
                         "camera_id": cam, "timestamp": ts, "image_path": f"{cam_dir.name}/{e.name}",
                         "file_size_bytes": e.stat().st_size, "_path": e.path, "_name_issue": issue})
    return rows


def flag_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Same image_id twice -> duplicate. Same pixels as the camera's previous kept frame -> frozen_frame.

    A frozen camera keeps serving its last frame, so consecutive files are byte-identical (after
    the HTML trailer is removed). Only the first of a run is kept; repeats carry no new information.
    Near-duplicates (dhash within NEAR_DUP_BITS) are only counted per camera, not dropped: a quiet
    road at night legitimately looks the same 10 minutes later.
    """
    df = df.sort_values(["camera_id", "timestamp", "image_path"]).reset_index(drop=True)
    ok = df["issue"] == ""
    dup_id = df["image_id"].notna() & df.duplicated("image_id", keep="first")
    df.loc[ok & dup_id, "issue"] = "duplicate"

    ok = df["issue"] == ""
    prev_md5 = df[ok].groupby("camera_id")["content_md5"].shift()
    frozen = (df.loc[ok, "content_md5"] == prev_md5)
    df.loc[frozen[frozen].index, "issue"] = "frozen_frame"
    # any other exact repeat within the camera (not consecutive) is also a stale frame
    ok = df["issue"] == ""
    rep = ok & df.duplicated(["camera_id", "content_md5"], keep="first")
    df.loc[rep, "issue"] = "frozen_frame"

    ok = df["issue"] == ""
    h = df.loc[ok, "dhash"].map(lambda x: int(x, 16))
    prev = h.groupby(df.loc[ok, "camera_id"]).shift()
    dist = [bin(a ^ int(b)).count("1") if pd.notna(b) else None for a, b in zip(h, prev)]
    df["dhash_dist_prev"] = pd.Series(dist, index=h.index, dtype="Int64")
    return df


def scan(images_dir: Path, workers: int | None = None) -> pd.DataFrame:
    rows = list_files(images_dir)
    print(f"  measuring {len(rows):,} files ...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        stats = list(ex.map(analyze, [r["_path"] for r in rows], chunksize=256))
    df = pd.DataFrame([{**r, **s} for r, s in zip(rows, stats)])
    df["issue"] = df["_name_issue"].where(df["_name_issue"] != "", df["issue"])
    df["camera_id"] = df["camera_id"].astype("Int64")
    df = flag_duplicates(df)
    df["is_valid_file"] = df["issue"] == ""
    return df[MANIFEST_COLS]


def quality_by_camera(df: pd.DataFrame) -> pd.DataFrame:
    valid = df[df["is_valid_file"]].copy()
    grid = study_bins(valid["timestamp"].min(), valid["timestamp"].max())
    expected = len(grid)

    out = []
    for cam, g in valid.groupby("camera_id"):
        ts = g["timestamp"].sort_values()
        same_day = ts.dt.date == ts.shift().dt.date  # the overnight pause is not a gap
        diffs = ts.diff().dt.total_seconds().div(60)[same_day]
        gaps = diffs[diffs > GAP_MIN]
        bins = ts.dt.floor(f"{EXPECTED_INTERVAL_MIN}min")
        bins = bins[bins.isin(grid)].nunique()
        out.append({
            "camera_id": cam,
            "n_images_valid": len(g),
            "n_images_bad": int(((df["camera_id"] == cam) & ~df["is_valid_file"]).sum()),
            "first_timestamp": ts.iloc[0],
            "last_timestamp": ts.iloc[-1],
            "median_interval_min": round(diffs.median(), 1) if len(diffs) else None,
            "n_bins_covered": bins,
            "coverage_ratio": round(bins / expected, 3),
            "n_gaps": len(gaps),
            "longest_gap_min": round(gaps.max(), 0) if len(gaps) else 0,
        })
    q = pd.DataFrame(out)
    issues = pd.crosstab(df["camera_id"], df["issue"]).drop(columns="", errors="ignore").add_prefix("n_")
    near = (df["dhash_dist_prev"] <= NEAR_DUP_BITS).groupby(df["camera_id"]).sum().rename("n_near_duplicate")
    q = q.merge(issues, left_on="camera_id", right_index=True, how="left")
    q = q.merge(near, left_on="camera_id", right_index=True, how="left")
    return q.fillna({c: 0 for c in issues.columns})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images-dir", type=Path, default=DEFAULT_IMAGES_DIR)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()
    if not args.images_dir.is_dir():
        raise SystemExit(f"images folder not found: {args.images_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    df = scan(args.images_dir)
    q = quality_by_camera(df)
    df.to_csv(args.out_dir / "image_manifest.csv", index=False, encoding=CSV_ENCODING)
    q.to_csv(args.out_dir / "image_quality_by_camera.csv", index=False, encoding=CSV_ENCODING)

    print(f"{len(df):,} files, {df['camera_id'].nunique()} cameras, "
          f"{df['timestamp'].min()} -> {df['timestamp'].max()}")
    print(f"valid: {df['is_valid_file'].sum():,}; issues: "
          f"{df.loc[~df['is_valid_file'], 'issue'].value_counts().to_dict()}")
    print(f"coverage_ratio: median {q['coverage_ratio'].median():.3f}, "
          f"min {q['coverage_ratio'].min():.3f} (camera {q.loc[q['coverage_ratio'].idxmin(), 'camera_id']})")
    print(f"cameras with gaps > {GAP_MIN} min: {(q['n_gaps'] > 0).sum()}")
    print(f"saved -> {args.out_dir}")


if __name__ == "__main__":
    main()
