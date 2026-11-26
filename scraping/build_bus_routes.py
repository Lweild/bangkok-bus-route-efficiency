"""Step 3 - turn raw BMTA JSON + My Maps KML into clean route tables.

Outputs
  data/processed/bus_routes.csv      one row per (route_id, direction) polyline, geometry as WKT
  data/processed/bus_routes.geojson  same rows as GeoJSON (for the dashboard / GeoPandas)
  data/processed/bus_stops.csv       Point placemarks from each route map (terminals, connection points)

Key decisions
  * route_id = BMTA "reform" code (e.g. "1-35E"). The same route is listed once per vehicle
    type with a different BMTA id, so BMTA rows are grouped by route_id.
  * Several BMTA links point at another route's map (data-entry errors on bmta.co.th).
    geometry_verified=False when no line name in the KML mentions the route's own code;
    downstream steps should ignore those geometries.
"""
import json
import re
from collections import defaultdict

import geopandas as gpd
import pandas as pd
from lxml import etree
from shapely.geometry import LineString, MultiLineString, Point
from shapely.ops import linemerge

from config import (
    BMTA_ROUTES_JSON, BUS_ROUTES_CSV, BUS_ROUTES_GEOJSON, BUS_STOPS_CSV, KML_DIR, UTM_47N, WGS84,
)
from download_route_kml import extract_mid

NS = {"k": "http://www.opengis.net/kml/2.2"}
REFORM_CODE_RE = re.compile(r"(\d+-\d+E?)")
MAIN_DIRECTIONS = {"outbound", "return", "loop_left", "loop_right"}


# ---------------------------------------------------------------- parsing helpers
def reform_code(text: str) -> str | None:
    m = REFORM_CODE_RE.search(re.sub(r"\s+", "", text or ""))
    return m.group(1) if m else None


def old_route_number(text: str) -> str | None:
    """'26E (1-35E)' -> '26E'; '95ก. ( 1-11)' -> '95ก'; 'ใหม่ (2-36)' / '3-19E' -> None."""
    head = (text or "").split("(")[0].strip().rstrip(".")
    if not head or head == "ใหม่" or REFORM_CODE_RE.fullmatch(head.replace(" ", "")):
        return None
    return head


def classify_direction(line_name: str) -> str:
    n = line_name.replace("\xa0", " ")
    if "เลี่ยง" in n:  # temporary detour around a road closure
        return "detour_return" if "กลับ" in n else "detour_outbound"
    if any(k in n for k in ("ขยาย", "เพิ่มช่วง", "เสริม")):  # extension / supplementary segment
        return "extension"
    if "วนซ้าย" in n:
        return "loop_left"
    if "วนขวา" in n:
        return "loop_right"
    if "กลับ" in n:  # check "return" first: "เที่ยวกลับ" does not contain "ไป", but be explicit
        return "return"
    if "ไป" in n:
        return "outbound"
    return "unknown"


def fill_unnamed_pair(lines: list[dict]) -> None:
    """Maps with exactly two main lines but no direction words: first drawn = outbound."""
    unknown = [ln for ln in lines if ln["direction"] == "unknown"]
    if len(unknown) == 2 and len(lines) == 2:
        unknown[0]["direction"], unknown[1]["direction"] = "outbound", "return"


def parse_coords(text: str) -> list[tuple[float, float]]:
    pts = []
    for tok in (text or "").split():
        lon, lat, *_ = tok.split(",")
        pts.append((float(lon), float(lat)))
    return pts


def parse_kml(path) -> tuple[str, list[dict], list[dict]]:
    """Return (map title, lines, points) from one My Maps KML file."""
    tree = etree.parse(str(path))
    doc_name = (tree.findtext("k:Document/k:name", namespaces=NS) or "").strip()
    lines, points = [], []
    for pm in tree.iterfind(".//k:Placemark", NS):
        name = (pm.findtext("k:name", namespaces=NS) or "").strip()
        folder = pm.getparent()
        folder_name = (folder.findtext("k:name", namespaces=NS) or "").strip() if folder is not None else ""
        line_parts = [parse_coords(ls.findtext("k:coordinates", namespaces=NS))
                      for ls in pm.iterfind(".//k:LineString", NS)]
        line_parts = [p for p in line_parts if len(p) >= 2]
        if line_parts:
            geom = LineString(line_parts[0]) if len(line_parts) == 1 else linemerge(MultiLineString(line_parts))
            lines.append({"line_name": name, "folder": folder_name, "geometry": geom,
                          "direction": classify_direction(name)})
            continue
        pt = pm.find(".//k:Point/k:coordinates", NS)
        if pt is not None:
            (lon, lat), *_ = parse_coords(pt.text)
            points.append({"stop_name": name, "folder": folder_name, "lat": lat, "lon": lon})
    fill_unnamed_pair(lines)
    return doc_name, lines, points


# ---------------------------------------------------------------- main build
def group_bmta_routes(raw: list[dict]) -> dict[str, dict]:
    """Collapse BMTA rows (one per vehicle type) into one record per reform code."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in raw:
        # Airport express routes (A1, A2...) have no reform code; use their own label.
        code = reform_code(r["route"]) or r["route"].strip()
        groups[code].append(r)

    routes = {}
    for code, rows in groups.items():
        first = rows[0]
        mids = sorted({m for r in rows if (m := extract_mid(r.get("link")))})
        routes[code] = {
            "route_id": code,
            "route_no_old": next((o for r in rows if (o := old_route_number(r["route"]))), None),
            "route_label": first["route"].strip(),
            "bmta_ids": "|".join(str(r["id"]) for r in rows),
            "service_types": "|".join(sorted({r["type"] for r in rows})),
            "source_th": first["source_th"],
            "destination_th": first["destination_th"],
            "operating_area": first["area_en"],
            "operating_hours": first["period"],
            "fare_thb": first["price"],
            "uses_expressway": first.get("path_type") == "ทางด่วน",
            "n_stops_outbound": len(first.get("stopped_points") or []),
            "n_stops_return": len(first.get("returned_points") or []),
            "stops_outbound_th": " > ".join(p["name_th"] for p in first.get("stopped_points") or []),
            "stops_return_th": " > ".join(p["name_th"] for p in first.get("returned_points") or []),
            "map_mids": mids,
        }
    return routes


def main() -> None:
    raw = json.loads(BMTA_ROUTES_JSON.read_text(encoding="utf-8"))
    routes = group_bmta_routes(raw)
    print(f"{len(raw)} BMTA rows -> {len(routes)} unique routes")

    line_rows, stop_rows = [], []
    for code, meta in routes.items():
        for mid in meta.pop("map_mids"):
            kml = KML_DIR / f"{mid}.kml"
            if not kml.exists():
                print(f"  ! missing KML for {code}: {mid}")
                continue
            doc_name, lines, points = parse_kml(kml)
            labels = [doc_name] + [ln["line_name"] for ln in lines]
            codes_in_map = {c for t in labels if (c := reform_code(t))}
            # Unverified only when the map names a *different* route; maps that name no code
            # at all (e.g. airport buses) get the benefit of the doubt if the title matches.
            verified = code in codes_in_map or (not codes_in_map and code in doc_name)
            for ln in lines:
                line_rows.append({**meta, "direction": ln["direction"],
                                  "line_name": ln["line_name"], "map_mid": mid, "map_title": doc_name,
                                  "geometry_verified": verified, "geometry": ln["geometry"]})
            for pt in points:
                stop_rows.append({"route_id": code, "map_mid": mid, **pt})

    gdf = gpd.GeoDataFrame(line_rows, geometry="geometry", crs=WGS84)
    gdf["is_main_direction"] = gdf["direction"].isin(MAIN_DIRECTIONS)
    gdf["length_km"] = (gdf.to_crs(UTM_47N).length / 1000).round(2)
    gdf = gdf.sort_values(["route_id", "direction"]).reset_index(drop=True)

    gdf.to_file(BUS_ROUTES_GEOJSON, driver="GeoJSON")
    out = pd.DataFrame(gdf.drop(columns="geometry"))
    out["geometry_wkt"] = gdf.geometry.to_wkt(rounding_precision=6)
    out.to_csv(BUS_ROUTES_CSV, index=False, encoding="utf-8-sig")  # utf-8-sig so Excel shows Thai
    pd.DataFrame(stop_rows).to_csv(BUS_STOPS_CSV, index=False, encoding="utf-8-sig")

    bad = sorted(gdf.loc[~gdf["geometry_verified"], "route_id"].unique())
    print(f"saved {len(gdf)} route lines ({gdf['route_id'].nunique()} routes) -> {BUS_ROUTES_CSV}")
    print(f"direction counts: {gdf['direction'].value_counts().to_dict()}")
    print(f"unverified geometry (link points at another route's map): {bad}")
    print(f"saved {len(stop_rows)} map points -> {BUS_STOPS_CSV}")


if __name__ == "__main__":
    main()
