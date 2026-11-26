"""Shared paths and constants for the bus-route scraping / geospatial module (person 3)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
KML_DIR = RAW_DIR / "kml"
PROCESSED_DIR = ROOT / "data" / "processed"

CCTV_INFO_CSV = ROOT / "cctv" / "cctv_info.csv"

BMTA_ROUTES_JSON = RAW_DIR / "bmta_routes.json"
BUS_ROUTES_CSV = PROCESSED_DIR / "bus_routes.csv"
BUS_ROUTES_GEOJSON = PROCESSED_DIR / "bus_routes.geojson"
BUS_STOPS_CSV = PROCESSED_DIR / "bus_stops.csv"
CAMERA_ROUTE_MAPPING_CSV = PROCESSED_DIR / "camera_route_mapping.csv"

BMTA_BUS_LINES_URL = "https://www.bmta.co.th/bus-lines"
MYMAPS_KML_URL = "https://www.google.com/maps/d/kml?mid={mid}&forcekml=1"

WGS84 = "EPSG:4326"
UTM_47N = "EPSG:32647"  # metric CRS covering Bangkok; use for distances/buffers

for d in (RAW_DIR, KML_DIR, PROCESSED_DIR):
    d.mkdir(parents=True, exist_ok=True)
