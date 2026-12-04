"""Build dashboard/data.js for the BI dashboard (person 6).

Run from the repo root:  python dashboard/build_dashboard_data.py

Reads only finished outputs (no recomputation of results):
  data/processed/statistics/*        (person 5)
  data/processed/modeling/*          (person 4)
  data/processed/bus_routes.csv      (person 3)
  data/processed/cameras_clean.csv   (person 2)

Rules from data/processed/statistics/README.md are applied here:
  - scenario = all_pairs_occ95 only
  - a rank only where rank_all_day is present; unranked routes keep their status, never a 0 score
  - empty stays empty (null in JSON), never 0
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"
OUT = ROOT / "dashboard" / "data.js"
SCENARIO = "all_pairs_occ95"
PERIODS = ["morning_06_09", "daytime_09_16", "evening_16_19", "late_19_21"]


def clean(v):
    """JSON-safe scalar: NaN -> None, numpy -> python, floats rounded."""
    if v is None:
        return None
    if isinstance(v, float) or hasattr(v, "dtype"):
        try:
            f = float(v)
        except (TypeError, ValueError):
            return v.item() if hasattr(v, "item") else v
        if math.isnan(f):
            return None
        if hasattr(v, "dtype") and v.dtype.kind in "iub":
            return v.item()
        return round(f, 2)
    return v


def records(df: pd.DataFrame) -> list[dict]:
    return [{k: clean(v) for k, v in row.items()} for row in df.to_dict("records")]


def period_of(hhmm: str) -> str:
    h = int(hhmm[:2])
    if h < 9:
        return "morning_06_09"
    if h < 16:
        return "daytime_09_16"
    if h < 19:
        return "evening_16_19"
    return "late_19_21"


# --- geometry: parse WKT LINESTRING and simplify (Douglas-Peucker, no shapely needed)
def parse_wkt(wkt: str) -> list[tuple[float, float]]:
    body = wkt[wkt.index("(") + 1 : wkt.rindex(")")].replace("(", "").replace(")", "")
    pts = []
    for pair in body.split(","):
        x, y = pair.split()[:2]
        pts.append((float(x), float(y)))
    return pts


def dp(pts, eps):
    if len(pts) < 3:
        return pts
    (x1, y1), (x2, y2) = pts[0], pts[-1]
    dx, dy = x2 - x1, y2 - y1
    norm = math.hypot(dx, dy) or 1e-12
    dmax, idx = 0.0, 0
    for i in range(1, len(pts) - 1):
        x0, y0 = pts[i]
        d = abs(dy * x0 - dx * y0 + x2 * y1 - y2 * x1) / norm
        if d > dmax:
            dmax, idx = d, i
    if dmax > eps:
        return dp(pts[: idx + 1], eps)[:-1] + dp(pts[idx:], eps)
    return [pts[0], pts[-1]]


def main() -> None:
    import sys

    sys.setrecursionlimit(10000)
    st = P / "statistics"
    md = P / "modeling"

    # ---- routes (main table)
    rs = pd.read_csv(st / "route_summary.csv", dtype={"route_id": str})
    bus = pd.read_csv(P / "bus_routes.csv", dtype={"route_id": str, "route_no_old": str})
    first = bus.drop_duplicates("route_id").set_index("route_id")
    rs["route_no"] = rs["route_id"].map(first["route_no_old"])
    rs["fare_thb"] = rs["route_id"].map(first["fare_thb"])
    rs["operating_hours"] = rs["route_id"].map(first["operating_hours"])
    rs["service_types"] = rs["route_id"].map(first["service_types"])
    keep = [
        "route_id", "route_no", "route_label", "ranking_status", "rank_all_day", "score_all_day",
        "sd_between_days", "cv_pct", "eligible_days", "n_sites_expected", "n_pairs_used",
        "n_unresolved_pairs", *[f"score_{p}" for p in PERIODS], "peak_period",
        "evening_minus_daytime", "weekday_score", "weekend_score", "top10_in_n_alternatives",
        "rank_shift_all_pairs_count95", "identical_site_group", "origin_th", "destination_th",
        "uses_expressway", "length_km", "fare_thb", "operating_hours", "service_types",
    ]
    routes = records(rs[keep])

    # ---- route geometry: one main-direction line per route (outbound / loop first)
    order = {"outbound": 0, "loop_left": 1, "loop_right": 2, "return": 3}
    g = bus[bus["is_main_direction"] & bus["geometry_verified"]].copy()
    g["o"] = g["direction"].map(order).fillna(9)
    g = g.sort_values(["route_id", "o"]).drop_duplicates("route_id")
    geom = {}
    for rid, wkt in zip(g["route_id"], g["geometry_wkt"]):
        pts = dp(parse_wkt(wkt), 0.00025)
        geom[rid] = [[round(y, 5), round(x, 5)] for x, y in pts]  # [lat, lon]

    # ---- cameras + their mean score per period over the week
    cams = pd.read_csv(P / "cameras_clean.csv")
    cs = pd.read_csv(md / "camera_scores.csv.gz", usecols=["camera_id", "time_bin", "camera_score"])
    cs["period"] = cs["time_bin"].str[11:16].map(period_of)
    per = cs.groupby(["camera_id", "period"])["camera_score"].mean().unstack()
    per["all_day"] = cs.groupby("camera_id")["camera_score"].mean()
    cams = cams.merge(per, left_on="camera_id", right_index=True, how="left")
    camera_rows = records(
        cams[["camera_id", "location_th", "location_label", "latitude", "longitude", "n_routes",
              *PERIODS, "all_day"]]
    )
    for row, lat, lon in zip(camera_rows, cams["latitude"], cams["longitude"]):
        row["latitude"], row["longitude"] = round(float(lat), 6), round(float(lon), 6)  # keep metre precision

    # ---- which cameras sit on which route (the all_pairs scenario uses every pair)
    mp = pd.read_csv(md / "mapping_used.csv", dtype={"route_id": str})
    mp = mp[mp["included_all"]]
    route_cams: dict[str, list] = {}
    for r in mp.sort_values(["route_id", "position_km"]).itertuples():
        route_cams.setdefault(r.route_id, []).append(
            {"camera_id": int(r.camera_id), "km": clean(r.position_km), "dist_m": clean(r.distance_m),
             "uncertain": bool(r.unresolved_flag)}
        )

    # ---- 10-minute profile per route (scenario only)
    tp = pd.read_csv(md / "route_time_profiles.csv", dtype={"route_id": str})
    tp = tp[tp["scenario"] == SCENARIO]
    times = sorted(tp["clock_time"].unique())
    piv = tp.pivot(index="route_id", columns="clock_time", values="mean_score").reindex(columns=times)
    profiles = {rid: [clean(v) for v in row] for rid, row in zip(piv.index, piv.values)}

    overall = records(pd.read_csv(st / "time_profile_summary.csv"))
    period_summary = records(pd.read_csv(st / "period_summary.csv"))
    ww = records(pd.read_csv(st / "weekday_weekend_summary.csv"))
    pdiff = pd.read_csv(st / "paired_period_differences.csv")
    pdiff = records(pdiff[pdiff["scenario"] == SCENARIO])
    daily = records(pd.read_csv(st / "paired_daily_means.csv"))
    robust = records(pd.read_csv(st / "rank_robustness.csv"))
    groups = records(pd.read_csv(st / "identical_site_groups.csv"))
    cov = records(pd.read_csv(st / "coverage_by_date_period.csv"))

    # internal consistency checks (fail loudly rather than ship a dashboard that disagrees)
    ranked = [r for r in routes if r["rank_all_day"] is not None]
    assert len(ranked) == 68, len(ranked)
    assert all(r["score_all_day"] is not None for r in ranked)
    assert sum(p["routes_peaking_here"] or 0 for p in period_summary if p["period"] != "all_day") == 68

    data = {
        "scenario": SCENARIO,
        "dates": ["2026-08-25", "2026-08-31"],
        "times": times,
        "periods": PERIODS,
        "routes": routes,
        "geometry": geom,
        "cameras": camera_rows,
        "route_cameras": route_cams,
        "profiles": profiles,
        "overall_profile": overall,
        "period_summary": period_summary,
        "weekday_weekend": ww,
        "period_differences": pdiff,
        "daily_differences": daily,
        "rank_robustness": robust,
        "identical_groups": groups,
        "coverage": cov,
    }
    js = "// generated by dashboard/build_dashboard_data.py, do not edit\nwindow.DASH = " + json.dumps(
        data, ensure_ascii=False, separators=(",", ":")
    ) + ";\n"
    OUT.write_text(js, encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}: {OUT.stat().st_size/1024:.0f} KB, "
          f"{len(routes)} routes ({len(ranked)} ranked), {len(geom)} lines, {len(camera_rows)} cameras")


if __name__ == "__main__":
    main()
