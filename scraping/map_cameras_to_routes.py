"""Step 4 - match each CCTV camera to the bus routes that pass it.

Method
  1. Cameras (cctv_info.csv) and route polylines (bus_routes.geojson) -> UTM 47N (metres).
  2. Candidate pairs = every main-direction, geometry-verified route line within
     CANDIDATE_RADIUS_M of a camera (spatial join on a buffer).
  3. Per (camera, route): min distance over directions, which directions pass, and the
     camera's position along the route (km from the route's start) for ordering cameras.
  4. is_route_at_camera() decides which candidates count as "this route passes this camera".

Output: data/processed/camera_route_mapping.csv  (one row per matched camera-route pair)
"""
import geopandas as gpd
import pandas as pd

from config import BUS_ROUTES_GEOJSON, CAMERA_ROUTE_MAPPING_CSV, CCTV_INFO_CSV, UTM_47N, WGS84

CANDIDATE_RADIUS_M = 300  # wide net; the real decision is in is_route_at_camera()
# Pair counts plateau between 25 m (599) and 50 m (627); past ~150 m parallel roads creep in.
# 50 m tolerates cameras mounted on footbridges / road edges without reaching parallel streets.
MAX_MATCH_DISTANCE_M = 50


def is_route_at_camera(distance_m: float, uses_expressway: bool) -> bool:
    """Should a route whose line passes `distance_m` metres from a camera count as passing it?

    Context from the data (100 cameras, 101 routes):
      - median camera-to-nearest-route distance is 1.2 m; 97 cameras have a route within 50 m
      - candidate pairs: <=15 m: 533, <=25 m: 599, <=50 m: 627, <=100 m: 645, <=300 m: 730
      - uses_expressway=True means the route spends part of its trip on an elevated tollway,
        which can run directly above a surface road that a camera is watching.
    """
    # Same threshold for expressway routes: uses_expressway is per route, not per segment,
    # so it can't tell us whether the bus is on the tollway at this camera (known limitation).
    return distance_m <= MAX_MATCH_DISTANCE_M


def load_cameras() -> gpd.GeoDataFrame:
    cam = pd.read_csv(CCTV_INFO_CSV)
    gdf = gpd.GeoDataFrame(cam, geometry=gpd.points_from_xy(cam.longitude, cam.latitude), crs=WGS84)
    return gdf.to_crs(UTM_47N)


def load_route_lines() -> gpd.GeoDataFrame:
    routes = gpd.read_file(BUS_ROUTES_GEOJSON)
    routes = routes[routes["geometry_verified"] & routes["is_main_direction"]]
    return routes.to_crs(UTM_47N).reset_index(drop=True)


def candidate_pairs(cams: gpd.GeoDataFrame, routes: gpd.GeoDataFrame) -> pd.DataFrame:
    buffers = cams[["camera_id", "geometry"]].copy()
    buffers["geometry"] = buffers.buffer(CANDIDATE_RADIUS_M)
    pairs = gpd.sjoin(buffers, routes, predicate="intersects", how="inner")

    cam_pt = cams.set_index("camera_id").geometry
    lines = routes.geometry
    pts = cam_pt.loc[pairs["camera_id"]].values
    lns = lines.loc[pairs["index_right"]].values
    pairs["distance_m"] = [p.distance(ln) for p, ln in zip(pts, lns)]
    pairs["position_km"] = [ln.project(p) / 1000 for p, ln in zip(pts, lns)]
    return pd.DataFrame(pairs.drop(columns="geometry"))


def collapse_directions(pairs: pd.DataFrame) -> pd.DataFrame:
    """One row per (camera, route): closest direction's distance/position + all directions seen."""
    pairs = pairs.sort_values("distance_m")
    agg = pairs.groupby(["camera_id", "route_id"], as_index=False).agg(
        distance_m=("distance_m", "first"),
        nearest_direction=("direction", "first"),
        position_km=("position_km", "first"),
        route_length_km=("length_km", "first"),
        directions=("direction", lambda s: "|".join(sorted(set(s)))),
        route_no_old=("route_no_old", "first"),
        route_label=("route_label", "first"),
        uses_expressway=("uses_expressway", "first"),
    )
    agg["distance_m"] = agg["distance_m"].round(1)
    agg["position_km"] = agg["position_km"].round(2)
    return agg


def main() -> None:
    cams = load_cameras()
    routes = load_route_lines()
    pairs = collapse_directions(candidate_pairs(cams, routes))

    keep = [is_route_at_camera(d, bool(e)) for d, e in zip(pairs["distance_m"], pairs["uses_expressway"])]
    mapping = pairs[keep].merge(
        cams[["camera_id", "location_en", "location_detail_en", "latitude", "longitude"]],
        on="camera_id", how="left",
    ).sort_values(["camera_id", "distance_m"])

    mapping.to_csv(CAMERA_ROUTE_MAPPING_CSV, index=False, encoding="utf-8-sig")

    per_cam = mapping.groupby("camera_id").size()
    unmatched = sorted(set(cams["camera_id"]) - set(per_cam.index))
    print(f"{len(pairs)} candidate pairs within {CANDIDATE_RADIUS_M} m -> kept {len(mapping)}")
    print(f"cameras matched: {per_cam.size}/{len(cams)}; routes per camera: "
          f"median {per_cam.median():.0f}, max {per_cam.max()}")
    print(f"routes with >=1 camera: {mapping['route_id'].nunique()}/{routes['route_id'].nunique()}")
    print(f"unmatched cameras: {unmatched}")
    print(f"saved -> {CAMERA_ROUTE_MAPPING_CSV}")


if __name__ == "__main__":
    main()
