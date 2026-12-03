"""Build analysis/insight_explorer.html: an interactive page for person 5 to explore person 4's scores.

Run from the repository root:  python analysis/build_insight_explorer.py
Reads only data/processed/modeling/*.csv and data/processed/bus_routes.csv (no network).
The page is a single file with the data embedded, so it opens offline by double-click.
"""
import json
import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
M = ROOT / "data" / "processed" / "modeling"
OUT = ROOT / "analysis" / "insight_explorer.html"
TEMPLATE = ROOT / "analysis" / "insight_explorer_template.html"

SCEN = ["all_pairs_occ95", "screened_occ95", "all_pairs_imputed_occ95",
        "all_pairs_occ90", "all_pairs_occ99", "all_pairs_count95"]
PERIODS = ["all_day", "morning_06_09", "daytime_09_16", "evening_16_19", "late_19_21"]


def num(x, nd=2):
    if x is None or (isinstance(x, float) and math.isnan(x)) or pd.isna(x):
        return None
    return round(float(x), nd)


def rd(name):
    return pd.read_csv(M / name, dtype={"route_id": str, "route_id_a": str, "route_id_b": str})


final = rd("route_scores_final.csv")
rank = rd("route_rankings.csv")
daily = rd("route_daily_scores.csv")
prof = rd("route_time_profiles.csv")
sens = rd("score_sensitivity.csv")
ov = rd("route_site_overlap.csv")
br = pd.read_csv(ROOT / "data" / "processed" / "bus_routes.csv", dtype={"route_id": str},
                 usecols=["route_id", "source_th", "destination_th", "service_types",
                          "uses_expressway", "length_km", "is_main_direction", "fare_thb"])

route_ids = sorted(final["route_id"].unique())
RIX = {r: i for i, r in enumerate(route_ids)}
SIX = {s: i for i, s in enumerate(SCEN)}
PIX = {p: i for i, p in enumerate(PERIODS)}
dates = sorted(daily["date"].unique())
DIX = {d: i for i, d in enumerate(dates)}

meta = (br[br["is_main_direction"]].groupby("route_id")
        .agg(src=("source_th", "first"), dst=("destination_th", "first"),
             svc=("service_types", "first"), xw=("uses_expressway", "max"),
             km=("length_km", "max"), fare=("fare_thb", "first")))

routes = []
for r in final.itertuples():
    m = meta.loc[r.route_id] if r.route_id in meta.index else None
    routes.append({
        "id": r.route_id, "label": str(r.route_label).strip(),
        "status": r.ranking_status, "sens": r.mapping_sensitivity_status,
        "sites": int(r.n_sites_expected), "pairs": int(r.n_pairs_used),
        "unres": int(r.n_unresolved_pairs), "cov": num(r.mean_temporal_coverage, 3),
        "shift": num(r.rank_shift, 0),
        "src": None if m is None else str(m.src).strip(),
        "dst": None if m is None else str(m.dst).strip(),
        "svc": None if m is None else str(m.svc),
        "xw": None if m is None else bool(m.xw),
        "km": None if m is None else num(m.km, 1),
    })
routes.sort(key=lambda x: RIX[x["id"]])

rk = [[SIX[r.scenario], RIX[r.route_id], PIX[r.period], num(r.mean_daily_score),
       num(r.std_daily_score), int(r.eligible_days), bool(r.rank_eligible), num(r.rank, 0)]
      for r in rank.itertuples() if r.scenario in SIX]

dl = [[SIX[r.scenario], RIX[r.route_id], DIX[r.date], PIX[r.period], num(r.eligible_score),
       num(r.mean_score), num(r.temporal_coverage, 3)]
      for r in daily.itertuples() if r.scenario in SIX and not pd.isna(r.mean_score)]

base = prof[prof["scenario"] == "all_pairs_occ95"]
times = sorted(base["clock_time"].unique())
TIX = {t: i for i, t in enumerate(times)}
pv = {}
for r in base.itertuples():
    arr = pv.setdefault(r.route_id, [None] * len(times))
    arr[TIX[r.clock_time]] = num(r.mean_score, 1)
pv = {RIX[k]: v for k, v in pv.items() if any(x is not None for x in v)}

sn = [[SIX[r.alternative_scenario], RIX[r.route_id], int(r.common_bins), num(r.baseline_mean),
       num(r.alternative_mean), num(r.paired_delta), bool(r.comparison_eligible),
       num(r.baseline_rank_common, 0), num(r.alternative_rank_common, 0), num(r.rank_shift, 0)]
      for r in sens.itertuples()]

ovl = [[RIX[r.route_id_a], RIX[r.route_id_b], int(r.shared_sites), num(r.site_jaccard, 3)]
       for r in ov.itertuples()]

data = {"scen": SCEN, "periods": PERIODS, "dates": dates, "times": times, "routes": routes,
        "rk": rk, "daily": dl, "prof": pv, "sens": sn, "ov": ovl}
blob = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
html = TEMPLATE.read_text(encoding="utf-8").replace("/*__DATA__*/null", blob)
OUT.write_text(html, encoding="utf-8")
print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size/1024:.0f} KB): "
      f"{len(routes)} routes, {len(rk)} ranking rows, {len(dl)} daily rows, {len(pv)} profiles")
