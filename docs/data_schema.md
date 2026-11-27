# Shared Data Schema (v0.3 draft)

Owner: คนที่ 2 (Data Engineering) · แก้ schema ต้องแจ้งทีมก่อน และเพิ่มเลข version

## หลักร่วม (ทุกไฟล์)

| เรื่อง | กติกา |
|---|---|
| ชื่อคอลัมน์ | `snake_case` ภาษาอังกฤษ |
| Encoding | CSV เป็น `utf-8-sig` (Excel อ่านภาษาไทยได้) |
| Join key กล้อง | `camera_id` (int) ห้ามใช้ชื่อสถานที่ join |
| Join key สาย | `route_id` = รหัสปฏิรูป BMTA เช่น `1-35E` (string) |
| เวลา | `timestamp` รูปแบบ `YYYY-MM-DD HH:MM:SS` เวลาไทย (Asia/Bangkok) ไม่ใส่ timezone suffix |
| ช่วงเวลา | `time_bin` = `timestamp` ปัดลง 10 นาที (เช่น 08:47:12 → 08:40:00) |
| ค่าว่าง | เว้นว่าง (อ่านเป็น NaN) ห้ามใช้ `-1`, `0` หรือ `"null"` แทนค่าที่ไม่รู้ |
| Boolean | `True` / `False` |
| พิกัด | WGS84 `latitude`, `longitude` (float, 5–6 ตำแหน่ง) |

## Data flow

```
cctv_images/ ──► [2] image_manifest.csv ──► [1] YOLO ──► vehicle_features.csv ─┐
cctv_info.csv ──► [2] cameras_clean.csv ───────────────────────────────────────┤
BMTA + My Maps ─► [3] bus_routes.csv, camera_route_mapping.csv ────────────────┤
                                                                               ▼
                                                      [2] cleaned_dataset.csv
                                                               │
                                              [4] modeling · [5] stats · [6] dashboard
```

---

## 1. `image_manifest.csv`, ผลิตโดย คนที่ 2

หนึ่งแถวต่อภาพ 1 ไฟล์ สร้างจากชื่อไฟล์ (parse จากขวา) คนที่ 1 ใช้ไฟล์นี้เป็นรายการภาพที่จะรัน YOLO

| column | type | ตัวอย่าง | หมายเหตุ |
|---|---|---|---|
| `image_id` | string | `137_20260825_084712` | `<camera_id>_<YYYYMMDD>_<HHMMSS>` unique |
| `camera_id` | int | `137` | |
| `timestamp` | datetime | `2026-08-25 08:47:12` | |
| `image_path` | string | `137/137_..._20260825_084712.jpg` | relative จาก `cctv/cctv_images/cctv_images/` |
| `file_size_bytes` | int | `40213` | |
| `image_format` | string | `JPEG` | `PNG` = ภาพขาวที่ระบบ BMA ใส่มาแทน (ตั้งชื่อเป็น .jpg) |
| `width`, `height` | int | `352`, `288` | ส่วนใหญ่ 352×288 ยกเว้นกล้อง 395 (348×261), 432 และ 1804 (246×205) |
| `mean_brightness`, `std_brightness` | float | `111.6`, `40.7` | วัดจากภาพ grayscale ย่อ 1/4 |
| `content_md5` | string | | hash ของตัวภาพ (ตัด HTML ท้ายไฟล์ออก) ใช้หาภาพซ้ำ |
| `dhash`, `dhash_dist_prev` | string, int | | perceptual hash และระยะห่างจากภาพก่อนหน้าของกล้องเดียวกัน (ข้อมูลประกอบ ไม่ได้ใช้ตัดภาพ) |
| `is_valid_file` | bool | `True` | **คนที่ 1 รัน YOLO เฉพาะแถวที่เป็น True** |
| `issue` | string | `blank_image` | ว่างถ้าปกติ ดูตารางด้านล่าง |

| `issue` | ความหมาย | จำนวนในข้อมูลจริง |
|---|---|---|
| `blank_image` | ภาพสีเดียวทั้งภาพ (`std_brightness` < 3) คือ PNG ขาวล้วน 400×266 | 504 |
| `frozen_frame` | ภาพตรงกับภาพก่อนหน้าของกล้องเดียวกันทุก byte (กล้องค้าง) เก็บไว้แค่ภาพแรก | 584 |
| `truncated` | ไฟล์ JPEG ขาด ไม่มี end marker | 2 |
| `zero_bytes`, `unreadable`, `duplicate`, `unparseable_name`, `camera_mismatch` | ไฟล์ว่าง / เปิดไม่ได้ / timestamp ซ้ำ / ชื่อผิดรูป / อยู่ผิดโฟลเดอร์ | 0 |

ไฟล์คู่กัน `image_quality_by_camera.csv` มีหนึ่งแถวต่อกล้อง คอลัมน์: `n_images_valid, n_images_bad, first/last_timestamp, median_interval_min, n_bins_covered, coverage_ratio, n_gaps (>20 นาที ภายในวันเดียวกัน), longest_gap_min, n_<issue>, n_near_duplicate`

สคริปต์: `python etl/build_image_manifest.py`

## 2. `vehicle_features.csv`, ผลิตโดย คนที่ 1 (YOLO)

หนึ่งแถวต่อภาพ ใช้ `image_id` จาก manifest เป็น key **ต้องมีทุกภาพใน manifest** ถ้าภาพใช้ไม่ได้ให้ใส่ `is_readable=False` แทนการตัดแถวทิ้ง

| column | type | หมายเหตุ |
|---|---|---|
| `image_id` | string | join กับ manifest |
| `camera_id` | int | |
| `timestamp` | datetime | |
| `n_car` | int | COCO class `car` |
| `n_motorcycle` | int | COCO `motorcycle` |
| `n_bus` | int | COCO `bus` |
| `n_truck` | int | COCO `truck` |
| `n_total` | int | ผลรวม 4 คลาสด้านบน |
| `occupancy_ratio` | float 0–1 | พื้นที่ bbox รถ / พื้นที่ถนน (ROI) ถ้าไม่มี ROI ให้ใช้ทั้งภาพ แล้วระบุใน `model_version` |
| `mean_confidence` | float 0–1 | ค่าเฉลี่ย confidence ของ detection ในภาพ |
| `is_readable` | bool | False = มืด/ฝน/ภาพดำ/กล้องหลุด |
| `model_version` | string | เช่น `yolov8m_conf0.25_fullframe` |

> ตกลงกันก่อนรัน: confidence threshold, ใช้ ROI หรือทั้งภาพ, นับเฉพาะ 4 คลาสนี้

## 3. `cameras_clean.csv`, ผลิตโดย คนที่ 2

ทำความสะอาดจาก `cctv_info.csv` หนึ่งแถวต่อกล้อง (100 แถว)

| column | type | หมายเหตุ |
|---|---|---|
| `camera_id` | int | PK |
| `location_th`, `location_detail_th` | string | ของเดิม (ถูกตัดท้าย) |
| `location_en`, `location_detail_en` | string | แก้ค่าผิด เช่น `connect BMAcctv` / ว่าง |
| `location_label` | string | ชื่อสั้นสำหรับ dashboard, unique |
| `latitude`, `longitude` | float | |
| `n_images` | int | นับจาก manifest (ไม่ใช้ `image_count` เดิม) |
| `n_routes` | int | จำนวนสายที่ผ่าน จาก `camera_route_mapping.csv` |
| `name_was_fixed` | bool | แก้ชื่อด้วยมือหรือไม่ |

## 4. `bus_routes.csv` / `camera_route_mapping.csv`, ผลิตโดย คนที่ 3

ใช้ตามที่มีใน `scraping/` คอลัมน์ที่ใช้ join:

- `camera_route_mapping.csv`: `camera_id, route_id, distance_m, nearest_direction, directions, position_km, route_length_km, uses_expressway` (หนึ่งแถวต่อคู่กล้อง–สาย)
- `bus_routes.csv`: `route_id, direction, is_main_direction, geometry_verified, length_km, geometry_wkt, …`

## 5. `cleaned_dataset.csv`, ผลิตโดย คนที่ 2 (ไฟล์หลักสำหรับ 4/5/6)

**Grain: หนึ่งแถวต่อ (`camera_id`, `time_bin`)** ครบทุก bin ของทุกกล้อง เฉพาะช่วงที่ระบบเก็บภาพ **06:00–20:50 ของทุกวัน** (25–31 ส.ค. 2026 = 7 วัน × 90 bin = 630 bin × 100 กล้อง = 63,000 แถว) ภาพเวลา 21:00–21:01 ซึ่งมีแค่ครึ่งหนึ่งของ camera-day ถูกตัดออก ถ้า bin ไหนไม่มีภาพ จะยังมีแถวนั้น โดยตั้ง `is_missing=True`

| column | type | หมายเหตุ |
|---|---|---|
| `camera_id` | int | |
| `time_bin` | datetime | ปัดลง 10 นาที |
| `image_id` | string | ภาพที่ใช้ใน bin นี้ (ว่างถ้าไม่มี) |
| `date` | date | `2026-08-25` |
| `hour` | int 0–23 | |
| `day_of_week` | int 0–6 | 0 = จันทร์ |
| `day_name` | string | `Mon`…`Sun` |
| `is_weekend` | bool | |
| `time_period` | string | `morning_peak` 07–09, `midday` 09–16, `evening_peak` 16–19, `evening` 19–22, `night` 22–07 |
| `is_rush_hour` | bool | morning_peak หรือ evening_peak |
| `n_car`, `n_motorcycle`, `n_bus`, `n_truck`, `n_total` | int / NaN | NaN ถ้า missing หรืออ่านไม่ได้ |
| `occupancy_ratio` | float / NaN | |
| `density_level` | string | `low` / `medium` / `high` ตาม quantile ของ `occupancy_ratio` **ภายในกล้องเดียวกัน** |
| `latitude`, `longitude` | float | จาก cameras_clean |
| `location_label` | string | |
| `n_routes` | int | |
| `is_missing` | bool | ไม่มีภาพใน bin นี้ |
| `is_readable` | bool | จาก YOLO |
| `is_imputed` | bool | ค่าถูกเติม (interpolate) หรือไม่ ใช้เฉพาะ gap ≤ 30 นาที |

กรณี bin เดียวมีหลายภาพ: เลือกภาพที่อ่านได้ และใกล้ต้น bin ที่สุด · ภาพที่ YOLO ไม่มีแถวให้ = อ่านไม่ได้ · สร้างด้วย `python etl/run_pipeline.py`

**Route-level analysis (คนที่ 4/6):** join `cleaned_dataset` กับ `camera_route_mapping` ด้วย `camera_id` จะได้ grain (`route_id`, `camera_id`, `time_bin`) แล้ว aggregate เป็น Route Congestion Score

---

## Open questions (ต้องตกลงในทีม)

1. คนที่ 1: ใช้ ROI ถนนหรือทั้งภาพสำหรับ `occupancy_ratio`?
2. คนที่ 1: ส่ง detection ระดับ bbox มาด้วยไหม (`detections.csv`) หรือแค่ count?
3. นิยามช่วง rush hour ข้างบนโอเคไหม?
4. ไฟล์ processed จะแชร์ทาง Google Drive หรือ commit เข้า git (ขนาดน่าจะ <10 MB ต่อไฟล์)?
