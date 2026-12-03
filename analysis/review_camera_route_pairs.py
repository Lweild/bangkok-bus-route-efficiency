"""Create a documented AI-assisted visual/spatial triage of every mapped pair.

Run from the repository root:
    .venv\\Scripts\\python analysis/review_camera_route_pairs.py

The image labels are based on the saved near-noon sample for all 100 cameras.
Pair assessments combine that visual label with the existing projected route
distance and route-level expressway metadata. They are triage, not ground truth.
"""

import csv
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = Path(__file__).resolve().parent
DATA_JS = ANALYSIS / "mapping_review_data.js"
CAMERA_CSV = ANALYSIS / "camera_road_review.csv"
OUTPUT = ANALYSIS / "camera_route_ai_review.csv"

# These are the only clearly multi-level/elevated roadway views among the 100
# reviewed images. The rest show their main observable traffic carriageway at
# street level; nearby rail/road flyovers are noted by this sampling caveat.
ELEVATED_CAMERAS = {"529", "572", "939"}
MIXED_CAMERAS = {"938", "1188"}


def read_json_from_js(path):
    raw = path.read_text(encoding="utf-8")
    prefix = "window.REVIEW_DATA = "
    if not raw.startswith(prefix) or not raw.rstrip().endswith(";"):
        raise ValueError(f"Unexpected review data format: {path}")
    return json.loads(raw[len(prefix):].rstrip()[:-1])


def classify_cameras(data):
    rows = []
    for camera in data["cameras"]:
        camera_id = str(camera["id"])
        if camera_id in ELEVATED_CAMERAS:
            level, confidence = "elevated", "high"
            note = "ภาพตัวอย่างเห็นช่องทางรถหลักอยู่บนทางยกระดับ; พิกัด 2 มิติอาจทับถนนระดับพื้นด้านล่าง"
        elif camera_id in MIXED_CAMERAS:
            level, confidence = "mixed", "high"
            note = "ภาพตัวอย่างเห็นการจราจรหลายระดับหรือทางยกระดับพาดผ่าน; ภาพนิ่งแยกช่องทางที่ตรงกับเส้นทางไม่ได้"
        else:
            level, confidence = "surface", "medium"
            note = "ภาพตัวอย่างแสดงถนนระดับพื้นเป็นช่องทางรถหลัก; เป็นการจัดระดับจากภาพตัวอย่างเดียว ไม่ยืนยันมุมมองหรือช่องทางรถเมล์"
        rows.append({
            "camera_id": camera_id,
            "sample_image": camera["image"] or "",
            "road_level": level,
            "image_review_confidence": confidence,
            "image_review_note": note,
        })
    return rows


def classify_pairs(data, camera_rows):
    camera_level = {row["camera_id"]: row["road_level"] for row in camera_rows}
    route_by_id = {str(route["id"]): route for route in data["routes"]}
    counts = Counter(pair["route_id"] for pair in data["pairs"])
    rows = []
    for pair in data["pairs"]:
        cid, rid = str(pair["camera_id"]), str(pair["route_id"])
        level = camera_level[cid]
        distance = float(pair["distance_m"])
        expressway = bool(pair["expressway"])
        route = route_by_id[rid]
        flags = []
        if distance > 40:
            flags.append("distance_over_40m")
        if expressway:
            flags.append("route_expressway_flag_is_route_wide")
        if level == "elevated":
            flags.append("camera_view_elevated")
        elif level == "mixed":
            flags.append("camera_view_has_multiple_levels")
        if counts[rid] == 1:
            flags.append("only_one_camera_covers_route")

        # Flyovers and elevated parallel roads need not be expressways.
        # A route-wide false flag cannot establish a segment-level mismatch.
        if level == "elevated" and not expressway:
            assessment = "uncertain"
            confidence = "low"
            evidence = ("ภาพกล้องเห็นช่องทางบนทางยกระดับ; ทางยกระดับไม่จำเป็นต้องเป็นทางด่วน "
                        "จึงใช้ uses_expressway=False สรุปว่าจับคู่ผิดไม่ได้ ต้องยืนยันระดับถนนเฉพาะช่วง")
        elif distance > 40 or expressway or level in {"mixed", "unclear"} or (level == "elevated" and expressway):
            assessment = "uncertain"
            confidence = "low"
            parts = []
            if distance > 40:
                parts.append("กล้องอยู่ห่างแนวเส้นทางมากกว่า 40 เมตร")
            if expressway:
                parts.append("ป้ายใช้ทางด่วนเป็นข้อมูลระดับทั้งสาย จึงไม่ยืนยันช่วงตรงกล้อง")
            if level == "mixed":
                parts.append("ภาพเห็นหลายระดับถนน แยกช่องทางรถเมล์ไม่ได้")
            if level == "elevated":
                parts.append("ภาพเห็นทางยกระดับ แต่ยังไม่มีระดับความสูงของเส้นทางในข้อมูลแผนที่")
            evidence = "; ".join(parts)
        else:
            assessment = "likely_match"
            confidence = "medium"
            evidence = ("แนวเส้นทางอยู่ภายใน 40 เมตรจากกล้อง ภาพเห็นถนนระดับพื้น และสายไม่มีธงใช้ทางด่วน; "
                        "ยังไม่มีทิศทางมุมกล้องหรือการตรวจช่วงถนนระดับเดียวกัน")

        rows.append({
            "camera_id": cid,
            "route_id": rid,
            "distance_m": round(distance, 2),
            "nearest_direction": pair["direction"],
            "route_position_km": round(float(pair["position_km"]), 3),
            "route_length_km": round(float(pair["route_length_km"]), 3),
            "uses_expressway_route_flag": expressway,
            "camera_road_level_from_image": level,
            "route_camera_count": counts[rid],
            "ai_assessment": assessment,
            "confidence": confidence,
            "evidence_flags": ";".join(flags),
            "ai_reason": evidence,
            "manual_status": "pending",
        })
    return rows


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows to write to {path}")
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    data = read_json_from_js(DATA_JS)
    camera_rows = classify_cameras(data)
    pair_rows = classify_pairs(data, camera_rows)
    write_csv(CAMERA_CSV, camera_rows)
    write_csv(OUTPUT, pair_rows)
    counts = Counter(row["ai_assessment"] for row in pair_rows)
    print(f"Camera image labels: {len(camera_rows)}")
    print(f"Pair assessments: {len(pair_rows)}")
    print(f"Assessment counts: {dict(counts)}")
    print(f"Saved {CAMERA_CSV.relative_to(ROOT)}")
    print(f"Saved {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
