"""ETL step 2: clean camera metadata (cctv_info.csv) -> cameras_clean.csv.

Fixes
  * English names that are placeholders ("connect BMAcctv"), blank, or carry translator junk
    ("17/5000 ..."). Placeholders/blanks are filled from FIXES (translated from the Thai name).
  * Repeated whitespace. Thai fields are kept as-is (they are truncated at source; nothing to recover).
  * location_label: a short unique name for the dashboard (location_en, plus [camera_id] if repeated).
  * n_images comes from the manifest when it exists (image_count in cctv_info is not trusted).
"""
import re

import pandas as pd

from config import (
    CAMERA_ROUTE_MAPPING_CSV, CAMERAS_CLEAN_CSV, CCTV_INFO_CSV, CSV_ENCODING, IMAGE_MANIFEST_CSV,
    LAT_RANGE, LON_RANGE,
)

# camera_id -> (location_en, location_detail_en); None keeps the existing value
FIXES = {
    915: ("Wongwian Yai Roundabout", "Wongwian Yai"),
    939: ("Mahatthai Intersection", "Mahatthai Intersection"),
    913: ("SAB Intersection", "SAB Intersection"),
    938: ("Ramkhamhaeng-Rama 9", "Ramkhamhaeng-Rama 9"),
    1589: ("Maen Si Intersection", "Maen Si Intersection"),
    572: (None, "Taling Chan on-ramp section"),
}
JUNK_PREFIX_RE = re.compile(r"^\d+/\d+\s+")  # "17/5000 " left over from a web translator


def tidy(s):
    if pd.isna(s):
        return s
    return JUNK_PREFIX_RE.sub("", re.sub(r"\s+", " ", str(s)).strip())


def clean(cam: pd.DataFrame) -> pd.DataFrame:
    df = cam.rename(columns={"location": "location_th", "location_detail": "location_detail_th"}).copy()
    before = df[["location_en", "location_detail_en"]].copy()
    for col in ["location_th", "location_detail_th", "location_en", "location_detail_en"]:
        df[col] = df[col].map(tidy)
    for cid, (loc, det) in FIXES.items():
        m = df["camera_id"] == cid
        if loc:
            df.loc[m, "location_en"] = loc
        if det:
            df.loc[m, "location_detail_en"] = det
    df["name_was_fixed"] = (df[["location_en", "location_detail_en"]].fillna("")
                            != before.fillna("")).any(axis=1)

    bad = df["location_en"].isna() | df["location_en"].str.contains("BMAcctv", na=False)
    if bad.any():
        raise ValueError(f"cameras still without an English name: {df.loc[bad, 'camera_id'].tolist()}")

    dup = df["location_en"].duplicated(keep=False)
    df["location_label"] = df["location_en"].where(~dup, df["location_en"] + " [" + df["camera_id"].astype(str) + "]")

    ok = df["latitude"].between(*LAT_RANGE) & df["longitude"].between(*LON_RANGE)
    if not ok.all():
        raise ValueError(f"coordinates outside Bangkok: {df.loc[~ok, 'camera_id'].tolist()}")
    return df


def main() -> None:
    cam = pd.read_csv(CCTV_INFO_CSV)
    df = clean(cam)

    if IMAGE_MANIFEST_CSV.exists():
        man = pd.read_csv(IMAGE_MANIFEST_CSV, usecols=["camera_id", "is_valid_file"])
        n = man[man["is_valid_file"]].groupby("camera_id").size()
        df["n_images"] = df["camera_id"].map(n).fillna(0).astype(int)
    else:
        print("  ! no image manifest yet; n_images left empty")
        df["n_images"] = pd.NA

    if CAMERA_ROUTE_MAPPING_CSV.exists():
        mp = pd.read_csv(CAMERA_ROUTE_MAPPING_CSV, usecols=["camera_id", "route_id"])
        df["n_routes"] = df["camera_id"].map(mp.groupby("camera_id")["route_id"].nunique()).fillna(0).astype(int)
    else:
        print("  ! no camera_route_mapping.csv (person 3) yet; n_routes left empty")
        df["n_routes"] = pd.NA

    cols = ["camera_id", "location_th", "location_detail_th", "location_en", "location_detail_en",
            "location_label", "latitude", "longitude", "n_images", "n_routes", "name_was_fixed"]
    df[cols].sort_values("camera_id").to_csv(CAMERAS_CLEAN_CSV, index=False, encoding=CSV_ENCODING)
    print(f"{len(df)} cameras, {int(df['name_was_fixed'].sum())} names fixed -> {CAMERAS_CLEAN_CSV}")


if __name__ == "__main__":
    main()
