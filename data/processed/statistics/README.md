# data/processed/statistics: ผลวิเคราะห์สถิติของคนที่ 5

สร้างด้วย `python analysis/statistical_insights.py` หรือ `python analysis/build_statistical_notebook.py` (รันจาก repo root)
อ่านข้อมูลจาก `data/processed/modeling/` (คนที่ 4) และ `data/processed/bus_routes.csv` (คนที่ 3) เท่านั้น
ไฟล์เป็น CSV UTF-8 BOM ควรอ่าน `route_id` เป็น string เวลาเป็น Asia/Bangkok ค่าว่างหมายถึงหลักฐานไม่พอ ห้ามแทนด้วย 0

## กติกาสำหรับ dashboard (คนที่ 6)

- ผลหลักคือ `scenario = all_pairs_occ95` ทุกไฟล์ที่มีคอลัมน์ `scenario` ต้องกรองค่านี้ก่อนแสดง scenario อื่นใช้เป็น robustness เท่านั้น
- แสดงอันดับเฉพาะสายที่ `rank_all_day` ไม่ว่าง (68 สาย) อีก 33 สายแสดงพร้อม `ranking_status` ได้ แต่ห้ามใส่คะแนน 0
- ชื่อแกนหรือ label ให้ใช้ "คะแนนความหนาแน่นสัมพัทธ์ ณ จุดกล้อง" หรือ "relative occupancy score (0–100)"
- ห้ามใช้คำว่า "เวลาเดินทาง", "ช้าที่สุด", "นาที" หรือข้อความที่บอกเหตุ–ผล
- สายใน `identical_site_groups.csv` ได้คะแนนเท่ากันเพราะใช้กล้องชุดเดียวกัน ควรแสดงเป็นกลุ่มหรือใส่หมายเหตุ
- `sd_between_days` คือความผันผวนระหว่างวัน ไม่ใช่ error bar และไม่ใช่ CI

## ไฟล์ (หนึ่งแถว = อะไร)

| ไฟล์ | หนึ่งแถว = | ใช้ทำอะไร | คอลัมน์สำคัญ |
|---|---|---|---|
| `route_summary.csv` | สาย (101 สาย) | **ตารางหลักของ dashboard** รวมอันดับ คะแนนแต่ละช่วง ช่วงที่พีค ผลจับคู่ วันธรรมดาและวันหยุด sensitivity กลุ่มกล้องซ้ำ และต้นทาง–ปลายทาง | `rank_all_day`, `score_all_day`, `score_<period>`, `peak_period`, `evening_minus_daytime`, `weekday_score`, `weekend_score`, `top10_in_n_alternatives`, `identical_site_group`, `uses_expressway` |
| `period_summary.csv` | ช่วงเวลา | สรุปการกระจายของคะแนนระหว่างสายในแต่ละช่วง และจำนวนสายที่พีคในช่วงนั้น | `median_score`, `q25`, `q75`, `routes_peaking_here` |
| `time_profile_summary.csv` | เวลาราย 10 นาที (06:00–20:50) | กราฟเส้นรูปแบบตามเวลาของวัน แสดงมัธยฐานพร้อมแถบ IQR ของสายที่จัดอันดับได้ (ผลหลัก) | `clock_time`, `median_score`, `q25`, `q75`, `n_routes` |
| `paired_period_differences.csv` | scenario × คู่ช่วงเวลา × กลุ่มวัน | ผลต่างแบบจับคู่ (สายและวันเดียวกัน) พร้อม CI แบบ day-block bootstrap | `mean_diff`, `ci95_low`, `ci95_high`, `ci_bonferroni_*`, `effect_size_dz`, `n_pairs`, `n_days`; `day_filter` มีค่า all, weekday, weekend |
| `paired_daily_means.csv` | คู่ช่วงเวลา × วัน | ผลต่างเฉลี่ยของแต่ละวัน (ผลหลัก) | `date`, `is_weekend`, `mean_diff`, `n_routes` |
| `route_paired_differences.csv` | คู่ช่วงเวลา × สาย | ผลต่างเฉลี่ยรายสาย (ผลหลัก) | `mean_diff`, `min_diff`, `max_diff`, `n_days` |
| `weekday_weekend_summary.csv` | ช่วงเวลา | วันธรรมดาเทียบเสาร์–อาทิตย์ เชิงพรรณนา (5 วันกับ 2 วัน) | `weekday_mean`, `weekend_mean`, `mean_diff`, `routes_weekend_higher` |
| `weekday_weekend_by_route.csv` | ช่วงเวลา × สาย | ค่าเฉลี่ยวันธรรมดาและวันหยุดรายสาย | `weekend_minus_weekday` |
| `rank_robustness.csv` | scenario ทางเลือก | อันดับเปลี่ยนแค่ไหนเมื่อเทียบกับผลหลัก | `spearman_rank_corr`, `median_abs_rank_shift`, `top10_retained` |
| `identical_site_groups.csv` | กลุ่มสาย | สายที่ใช้จุดกล้องชุดเดียวกันทั้งหมด (Jaccard = 1) | `route_labels`, `score_all_day` |
| `expressway_comparison.csv` | ใช้หรือไม่ใช้ทางด่วน | เชิงพรรณนา (ค่าระดับสาย, ฝั่งทางด่วนมี 9 สาย) | `n_routes`, `median_score` |
| `coverage_by_date_period.csv` | วัน × ช่วงเวลา | จำนวนสายที่มีคะแนนผ่านเกณฑ์ แสดงช่องว่างข้อมูลเช้า 27 ส.ค. | `routes_with_score`, `routes_expected` |
| `sample_sizes.csv` | การวิเคราะห์ | จำนวนตัวอย่างจริงและหน่วยของแต่ละการวิเคราะห์ | `n_units`, `unit` |

ค่า `period` ที่ใช้มี `morning_06_09`, `daytime_09_16`, `evening_16_19`, `late_19_21` และ `all_day`
ห้ามนับ `all_day` ซ้ำรวมกับอีกสี่ช่วง

## กราฟพร้อมใช้ (`analysis/statistical_figures/`)

| ไฟล์ | ใช้กับ insight |
|---|---|
| `fig1_daily_profile.png` | 1 รูปแบบตามเวลาของวัน |
| `fig2_period_comparison.png` | 1 การกระจายรายช่วงและจำนวนสายที่พีค |
| `fig3_evening_minus_daytime_by_day.png` | 2 เย็น − กลางวัน รายวัน |
| `fig4_weekday_vs_weekend.png` | 3 วันธรรมดา vs เสาร์–อาทิตย์ |
| `fig5_evening_effect_robustness.png` | 2 ผลเย็นในทุก scenario |
| `fig6_top_routes_rank_robustness.png` | 4, 5 อันดับของสายต้นตารางในแต่ละ scenario |
