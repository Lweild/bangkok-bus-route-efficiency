"""Build an interactive map to review camera-to-bus-route matches.

Run from the repository root: python analysis/build_mapping_review_map.py
Then open analysis/mapping_review.html in a browser with internet access for map tiles.
"""

import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

from pyproj import Transformer
from shapely import transform
from shapely.geometry import Point, shape


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
OUTPUT = Path(__file__).with_name("mapping_review_data.js")
CAMERA_REVIEW = Path(__file__).with_name("camera_road_review.csv")
REVIEW_QUEUE = Path(__file__).with_name("camera_route_review_queue.csv")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def sample_images():
    """Save one valid JPEG near noon per camera without walking the image tree."""
    selected = {}
    for row in read_csv(PROCESSED / "image_manifest.csv"):
        if row["is_valid_file"] != "True":
            continue
        timestamp = datetime.fromisoformat(row["timestamp"])
        priority = (abs(timestamp.hour * 60 + timestamp.minute - 720), timestamp)
        camera_id = row["camera_id"]
        if camera_id not in selected or priority < selected[camera_id][0]:
            selected[camera_id] = (priority, row["image_path"].replace("\\", "/"))
    image_dir = Path(__file__).with_name("mapping_review_images")
    image_dir.mkdir(exist_ok=True)
    urls = {}
    for camera_id, (_, relative_path) in selected.items():
        source = ROOT / "cctv" / "cctv_images" / relative_path
        data = source.read_bytes()
        if data.startswith(b"\xff\xd8"):
            end = data.rfind(b"\xff\xd9")
            if end < 0:
                raise ValueError(f"JPEG end marker missing: {source}")
            data = data[:end + 2]  # remove BMA's HTML trailer
        target = image_dir / f"{camera_id}.jpg"
        if not target.exists() or target.read_bytes() != data:
            target.write_bytes(data)
        urls[camera_id] = f"mapping_review_images/{camera_id}.jpg"
    return urls


def build():
    route_geojson = json.loads((PROCESSED / "bus_routes.geojson").read_text(encoding="utf-8"))
    mapping = read_csv(PROCESSED / "camera_route_mapping.csv")
    cameras = read_csv(ROOT / "cctv" / "cctv_info.csv")
    camera_reviews = {row["camera_id"]: row for row in read_csv(CAMERA_REVIEW)} if CAMERA_REVIEW.exists() else {}
    images = sample_images()

    to_meters = Transformer.from_crs("EPSG:4326", "EPSG:32647", always_xy=True).transform
    to_degrees = Transformer.from_crs("EPSG:32647", "EPSG:4326", always_xy=True).transform

    line_geometries = {}
    routes = {}
    lines = []
    for feature in route_geojson["features"]:
        props = feature["properties"]
        route_id = str(props["route_id"])
        routes.setdefault(route_id, {
            "id": route_id,
            "label": str(props.get("route_label") or route_id),
            "verified": False,
        })
        routes[route_id]["verified"] |= bool(props.get("geometry_verified"))
        if not props.get("is_main_direction"):
            continue
        direction = str(props.get("direction") or "")
        line_geometries.setdefault((route_id, direction), []).append(
            transform(shape(feature["geometry"]), to_meters, interleaved=False)
        )
        lines.append({
            "route_id": route_id,
            "direction": direction,
            "verified": bool(props.get("geometry_verified")),
            "geometry": feature["geometry"],
        })

    camera_rows = {}
    for camera in cameras:
        camera_id = str(camera["camera_id"])
        camera_rows[camera_id] = {
            "id": camera_id,
            "lat": float(camera["latitude"]),
            "lon": float(camera["longitude"]),
            "label": camera.get("location_en") or camera.get("location") or camera_id,
            "detail": camera.get("location_detail_en") or camera.get("location_detail") or "",
            "image": images.get(camera_id),
            "road_level": camera_reviews.get(camera_id, {}).get("road_level", "unreviewed"),
            "image_review_confidence": camera_reviews.get(camera_id, {}).get("image_review_confidence", ""),
            "image_review_note": camera_reviews.get(camera_id, {}).get("image_review_note", ""),
        }

    pairs = []
    for row in mapping:
        camera_id, route_id = str(row["camera_id"]), str(row["route_id"])
        camera = camera_rows[camera_id]
        camera_point = Point(camera["lon"], camera["lat"])
        camera_metric = transform(camera_point, to_meters, interleaved=False)
        choices = line_geometries.get((route_id, row["nearest_direction"]), [])
        if not choices:
            raise ValueError(f"No route line for {route_id} {row['nearest_direction']}")
        nearest = min(
            (line.interpolate(line.project(camera_metric)) for line in choices),
            key=lambda point: point.distance(camera_metric),
        )
        nearest_geo = transform(nearest, to_degrees, interleaved=False)
        pairs.append({
            "camera_id": camera_id,
            "route_id": route_id,
            "distance_m": float(row["distance_m"]),
            "direction": row["nearest_direction"],
            "directions": row["directions"],
            "position_km": float(row["position_km"]),
            "route_length_km": float(row["route_length_km"]),
            "expressway": row["uses_expressway"] == "True",
            "nearest_lat": nearest_geo.y,
            "nearest_lon": nearest_geo.x,
        })

    counts = Counter(pair["route_id"] for pair in pairs)
    for route in routes.values():
        route["camera_count"] = counts[route["id"]]

    with REVIEW_QUEUE.open("w", encoding="utf-8-sig", newline="") as f:
        fields = ["camera_id", "route_id", "distance_m", "nearest_direction", "uses_expressway",
                  "camera_road_level", "camera_image_confidence", "camera_image_note", "review_reason", "match_status", "review_note"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for pair in pairs:
            reasons = []
            if pair["distance_m"] > 40:
                reasons.append("distance_over_40m")
            if pair["expressway"]:
                reasons.append("route_uses_expressway_check_segment")
            if camera_rows[pair["camera_id"]]["road_level"] == "elevated":
                reasons.append("camera_elevated_check_route_level")
            if camera_rows[pair["camera_id"]]["road_level"] in {"mixed", "unclear"}:
                reasons.append("camera_view_multiple_or_unclear_road_levels")
            if counts[pair["route_id"]] == 1:
                reasons.append("only_one_camera_on_route")
            writer.writerow({
                "camera_id": pair["camera_id"], "route_id": pair["route_id"],
                "distance_m": round(pair["distance_m"], 2), "nearest_direction": pair["direction"],
                "uses_expressway": pair["expressway"],
                "camera_road_level": camera_rows[pair["camera_id"]]["road_level"],
                "camera_image_confidence": camera_rows[pair["camera_id"]]["image_review_confidence"],
                "camera_image_note": camera_rows[pair["camera_id"]]["image_review_note"],
                "review_reason": ";".join(reasons), "match_status": "pending", "review_note": "",
            })

    data = {
        "routes": sorted(routes.values(), key=lambda r: r["id"]),
        "cameras": sorted(camera_rows.values(), key=lambda c: int(c["id"])),
        "lines": lines,
        "pairs": pairs,
    }
    OUTPUT.write_text("window.REVIEW_DATA = " + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n",
                      encoding="utf-8")
    print(f"saved {OUTPUT.relative_to(ROOT)}")
    print(f"saved {REVIEW_QUEUE.relative_to(ROOT)}")
    print(f"{len(routes)} routes, {len(camera_rows)} cameras, {len(pairs)} camera-route pairs")
    print(f"{sum(p['distance_m'] > 40 for p in pairs)} pairs over 40 m; "
          f"{sum(p['expressway'] for p in pairs)} pairs on routes marked expressway")


if __name__ == "__main__":
    build()
