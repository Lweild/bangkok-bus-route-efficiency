# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

**Bangkok Bus Route Efficiency Analysis**: a group project for 2110403 Data Science and Data Engineering (DSDE-CEDT, 2026/1), built on the course's "Bangkok CCTV Image Analysis" assignment. Raw BMA traffic-camera images go into structured data, the analysis looks for spatial and temporal patterns, and a BI dashboard presents the results.

- **Submission deadline: Sun 6 Dec 2026** (Google Drive folder with source code and slides as a PDF, plus a 15-minute YouTube presentation video).
- Required grading components: Data Engineering (cleansing, preparation, ideally an end-to-end workflow), Data Science, BI Dashboard, and Insights.
- **Web scraping is a separate required task and does not count as Data Engineering.** It needs either ≥3 simple scraped or API sources, or ≥1 interactive source scraped with Playwright, Selenium or Crawlee. This repo's owner does that task (see below).

## Team split (6 people) and who owns what

| # | Module | Deliverable |
|---|--------|-------------|
| 1 | Computer Vision (YOLO vehicle detection, density, occupancy) | inference code + `vehicle_features.csv` |
| 2 | Data Engineering (merge YOLO output with CSVs, clean, handle timestamps) | ETL pipeline + `cleaned_dataset.csv` |
| **3** | **Web Scraping & Geospatial (this repo's owner)** | **Playwright scraper + `bus_routes.csv` + `camera_route_mapping.csv`** |
| 4 | Modeling (traffic patterns, travel-time estimate) | analysis notebook |
| 5 | Statistical analysis & insights | notebook + insight report |
| 6 | Dashboard | map of routes, density and results |

Data flow: (1) and (3) produce data in parallel, (2) merges it, then (4), (5) and (6) use the merged data. Person 2 owns the shared schema, so match the output column names to that schema. Travel time may not be measurable from still images. If no GPS or travel-time source turns up, person 4 falls back to a **Route Congestion Score**: bus routes ranked by the vehicle density at the cameras along them. `camera_route_mapping.csv` makes that score possible, so it must link each route to the cameras along it.

## Data in this repo

- `cctv/cctv_info.csv`: 100 cameras, one row each. Columns: `camera_id, location, location_detail, location_en, location_detail_en, latitude, longitude, ip_address, image_count`.
  - **Use `camera_id` as the join key.** Location names are not unique (88 unique Thai names and 81 English names across 100 rows), the Thai fields are truncated, and some English fields are wrong or missing (e.g. `"connect BMAcctv"`, `"17/5000 ..."`, a few blank).
  - Coordinates are WGS84 lat/lon (EPSG:4326). For distance or buffer work in GeoPandas, reproject to a metric CRS first; UTM 47N (EPSG:32647) covers Bangkok.
- `cctv/cctv_images/cctv_images/<camera_id>/`: about 61k JPEGs, around 600 per camera, taken every ~10 minutes from 25 to 31 Aug 2026.
  - Filename pattern: `<camera_id>_<location>_<location_detail>_<YYYYMMDD>_<HHMMSS>.jpg`. Filenames contain Thai text, so read them with UTF-8 and parse from the right (date and time are the last two `_` fields), because location fields can contain `_`.
  - This folder is large; don't glob or load all of it by accident.

## Environment

- Windows, Python 3.13, virtualenv at `.venv/`. Setup: `python -m venv .venv`, `.venv\Scripts\python -m pip install -r requirements.txt`, `.venv\Scripts\python -m playwright install chromium`.
- Set `PYTHONIOENCODING=utf-8` when printing Thai text in the console (the default cp1252 crashes). CSVs are written as `utf-8-sig` so Excel shows Thai.
- No tests yet.

## Bus-route pipeline (`scraping/`, person 3)

Run the scripts from inside `scraping/` (they import `config` as a sibling module), in this order. Each step reads the previous step's output:

1. `scrape_bmta_routes.py`: Playwright opens bmta.co.th/bus-lines (a client-rendered Nuxt app) and calls its `/api/car-routes?type=…&n=1000` endpoint from inside the page, for each service type. Output: `data/raw/bmta_routes.json`.
2. `download_route_kml.py`: each route's `link` is a Google My Maps embed. This step exports each map as KML (`/maps/d/kml?mid=…&forcekml=1`) to `data/raw/kml/`. It skips files already downloaded.
3. `build_bus_routes.py`: KML + JSON → `data/processed/bus_routes.csv` (+ `.geojson`, `bus_stops.csv`). Output has one row per (route, direction) line.
4. `map_cameras_to_routes.py`: spatial join in UTM 47N, keeping camera–route pairs within `MAX_MATCH_DISTANCE_M` (50 m). Output: `data/processed/camera_route_mapping.csv`.

Things that aren't obvious from the code:
- `route_id` is the BMTA reform code (`1-35E`). BMTA lists the same route once per vehicle type, each with a different `id`, so rows are grouped by reform code. A1/A2 airport buses have no code and keep their own label.
- `direction` is parsed from Thai line names: เที่ยวไป/ไป → outbound, เที่ยวกลับ/กลับ → return, วนซ้าย/วนขวา → loop_left/loop_right, เลี่ยง → detour, ขยาย/เพิ่มช่วง/เสริม → extension. Only outbound, return and loop lines are used for matching (`is_main_direction`).
- `geometry_verified=False` means bmta.co.th links that route to another route's map (5 routes, e.g. 195 (3-50) → 505's map). Those lines are excluded from matching.
- `uses_expressway` is set per route, not per road segment. A route can match a surface-road camera even where the bus is up on the tollway; this is a known limitation.
