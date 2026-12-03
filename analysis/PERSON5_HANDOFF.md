# ส่งต่องานคนที่ 4 → คนที่ 5

จัดทำ 3 ธันวาคม 2026 | ข้อมูล 25–31 สิงหาคม 2026 | เวลาไทย 06:00–20:50

เอกสารนี้ใช้ส่งต่องานผ่าน Git: คนที่ 4 ทำคะแนนและเตรียมข้อมูลแล้ว คนที่ 5 รับไปวิเคราะห์สถิติและเขียน insights ต่อ

## คนที่ 4 ทำอะไรเสร็จแล้ว

- ใช้ผล YOLO ที่ผ่าน ETL ใน `data/processed/cleaned_dataset.csv` จำนวน 63,000 แถว
  ผลหลักใช้ภาพจริงที่อ่านได้ 59,875 แถว; ค่าที่ ETL impute 903 แถวใช้เฉพาะ scenario เปรียบเทียบ
- ดูภาพตัวอย่างครบ 100 กล้อง คัดกรอง 627 คู่กล้อง–สาย และตรวจ geometry เพิ่มของ 93 คู่ที่มีข้อสงสัย
- ตัดสินใจใช้ครบ 627 คู่ในผลหลัก: 534 คู่ผ่านเกณฑ์คัดกรอง และ 93 คู่ใช้พร้อมธงความไม่แน่นอน
- ทำสูตรคะแนน 0–100, รวมกล้องใกล้กันเป็น site, รวมเป็นคะแนนสายรายเวลา/รายวัน/รายสัปดาห์
- ตั้งเกณฑ์คุณภาพข้อมูลและจัดอันดับ 68 สาย โดยเก็บอีก 33 สายพร้อมเหตุผลที่ไม่จัดอันดับ
- ทำ 6 scenarios เพื่อดูผลของ mapping, imputation, ค่า normalization และ feature ที่ใช้
- ทำ notebook พร้อมผลรัน กราฟ 4 ภาพ และ CSV สำหรับวิเคราะห์ต่อ รวมทั้งตรวจผลคำนวณย้อนกับข้อมูลต้นทางแล้ว

ผลทั้งหมดเป็นการวิเคราะห์ความหนาแน่นที่จุดกล้องในหนึ่งสัปดาห์ ยังไม่มี ground truth เวลาเดินทาง
การวิเคราะห์สถิติและ insight report ของคนที่ 5 **ยังไม่ได้ทำ** และเป็นงานที่ต้องรับต่อด้านล่าง

## หลัง pull repository ให้เริ่มตามนี้

1. อ่านไฟล์นี้ แล้วเปิด `analysis/route_congestion_model.ipynb` เพื่อดูวิธีคิดและผลรันของคนที่ 4
2. เปิด `data/processed/modeling/route_scores_final.csv` เพื่อดูอันดับหลักและธงคุณภาพของทุกสาย
3. ใช้ `data/processed/modeling/route_daily_scores.csv` เป็นข้อมูลเริ่มต้นของ notebook คนที่ 5
4. ถ้าไฟล์ผลลัพธ์อยู่ใน commit แล้ว ใช้ต่อได้ทันที หากไม่มีไฟล์ผลลัพธ์ ให้รันตามหัวข้อ “รันซ้ำ” ด้านล่าง

ในการส่งงานผ่าน Git ต้องมี `analysis/` และ `data/processed/modeling/` ใน commit หรือให้ผู้รับรันสร้างผลลัพธ์เอง
ไฟล์ `.csv.gz` เป็น CSV ที่บีบอัด อ่านด้วย `pd.read_csv(...)` ได้โดยตรง
การวิเคราะห์คะแนนต่อไม่ต้องใช้ภาพ CCTV ทั้งโฟลเดอร์

## งานที่คนที่ 5 ต้องทำต่อ

### 1. เตรียมชุดวิเคราะห์และบันทึกจำนวนตัวอย่าง

- สร้าง `analysis/statistical_insights.ipynb` เป็น notebook ใหม่ของคนที่ 5
- เลือก `scenario=all_pairs_occ95` เป็นผลหลัก และเลือก `rank_eligible=True` สำหรับข้อสรุปที่ต้องการข้อมูลตามเกณฑ์
- รายงานจำนวนสาย วันที่ใช้ได้ และจำนวนคู่วันจริงในแต่ละการเปรียบเทียบ ไม่ใช้จำนวนแถวรวมเป็น sample size โดยอัตโนมัติ
- ตรวจการขาดข้อมูลช่วงเช้าวันที่ 27 ส.ค. ผ่านกราฟ coverage/คอลัมน์ temporal_coverage และไม่เติม score ที่หายด้วย 0

### 2. สรุปภาพรวมและรูปแบบตามเวลา

- สรุป 10 สายคะแนนสูง/ต่ำ พร้อม `n_sites_expected`, `eligible_days`, `n_unresolved_pairs` และธง sensitivity
- เปรียบเทียบรูปแบบช่วงเช้า กลางวัน เย็น และค่ำ จากรายวันหรือ time profiles
- ทำกราฟสำหรับเล่า insight โดยใช้ชื่อแกนว่า relative occupancy score หรือคะแนนความหนาแน่นสัมพัทธ์
- แยกให้ชัดว่าคะแนนสูงสม่ำเสมอ หรือสูงเฉพาะบางช่วง; SD ระหว่างวันช่วยอธิบายความแปรปรวนได้ แต่ไม่ใช่ confidence interval

### 3. เปรียบเทียบด้วยข้อมูลที่จับคู่กัน

- เริ่มจากความต่าง “ช่วงเย็น − กลางวัน” ภายใน **สายเดียวกันและวันเดียวกัน** ใช้เฉพาะคู่ที่มีข้อมูลทั้งสองช่วงผ่านเกณฑ์
- รายงานความต่างเป็นหน่วยคะแนน จำนวนคู่วันที่ใช้ได้ และกราฟความต่างรายวันก่อนเลือกวิธีทดสอบ
- เปรียบเทียบวันธรรมดากับวันหยุดได้ในเชิงพรรณนา แต่ระบุว่ามีวันธรรมดาเพียง 5 วันและวันหยุด 2 วัน
- ถ้าทำ confidence interval หรือ hypothesis test ต้องอธิบายหน่วยตัวอย่างและ dependency ของข้อมูลก่อน
  ไม่ใช้แถวทุก 10 นาทีหรือทุกสายที่แชร์กล้องเป็น independent samples
- หากใช้ day-block bootstrap ให้รายงานว่ามีเพียง 7 day blocks และไม่อ้างว่าผลแทนทั้งปี

### 4. ตรวจว่า insight ยังอยู่เมื่อเปลี่ยนสมมติฐานหรือไม่

- ใช้ `score_sensitivity.csv` เทียบผลหลักกับ `screened_occ95`, imputed, q90/q99 และจำนวนรถ
- สรุปสายที่อันดับเปลี่ยนมาก และสายที่ไม่มี screened comparison ที่ผ่านเกณฑ์
- อธิบาย insight ที่ยังเห็นเหมือนเดิมกับ insight ที่ขึ้นกับสมมติฐาน แยกกันให้ชัด
- ตรวจ `route_site_overlap.csv` ก่อนสรุปว่าสองสายต่างกันหรือเหมือนกัน เพราะอาจใช้จุดกล้องชุดเดียวกัน

### 5. เขียน insight report และส่งต่อ dashboard/slides

- เขียน `analysis/INSIGHTS_REPORT.md` สรุปประมาณ 3–5 insights ที่มีตัวเลขและกราฟรองรับ
- แต่ละ insight ระบุไฟล์ต้นทาง, scenario, filter, ช่วงวันที่, จำนวนตัวอย่าง, ขนาดผล และข้อจำกัดที่เกี่ยวข้อง
- ส่งตารางที่ใช้ประกอบ insight ไว้ใน `data/processed/statistics/` และกราฟไว้ใน `analysis/statistical_figures/`
- ระบุคอลัมน์และ filter ให้คนทำ dashboard ใช้ตรงกัน โดยผลหลักต้องเป็น `all_pairs_occ95`
- หลีกเลี่ยงคำว่า “ใช้เวลาเดินทางนานที่สุด”, “ช้าที่สุดทั้งเส้นทาง” หรือข้อสรุปเหตุ–ผลจากคะแนนนี้

ชื่อไฟล์ของคนที่ 5 ด้านบนเป็น deliverables ที่เสนอให้สร้างต่อ ยังไม่มี notebook/report ส่วนนั้นในงานคนที่ 4

### เกณฑ์เสร็จของคนที่ 5

- [ ] Notebook สถิติรันตั้งแต่ต้นจนจบได้ และอ้างอิงไฟล์ผลคะแนนของคนที่ 4
- [ ] มีตาราง/กราฟภาพรวมและการเปรียบเทียบช่วงเวลาที่ระบุจำนวนตัวอย่างจริง
- [ ] มี effect size และข้อจำกัดของ uncertainty; ถ้ารายงาน p-value ต้องอธิบายสมมติฐานและ multiple comparisons
- [ ] ตรวจ sensitivity และกล้อง/site ที่ใช้ร่วมกันก่อนสรุป insight
- [ ] มี insight report 3–5 ข้อ พร้อมตารางและกราฟที่คนทำ dashboard/slides นำไปใช้ต่อได้
- [ ] บันทึกวิธีรันและ commit notebook/report/ผลสรุปที่เกี่ยวข้องไว้ใน repository

## ผลหลักและการเลือกข้อมูล

เปิด `analysis/route_congestion_model.ipynb` ซึ่งมีผลรัน ตาราง กราฟ และ checks อยู่แล้ว
ผลหลักอยู่ใน `data/processed/modeling/route_scores_final.csv` ครบ 101 สาย
สำหรับตารางหลาย scenarios เลือก `scenario=all_pairs_occ95`
และ `rank_eligible=True` ก่อนสรุปอันดับ คอลัมน์ `rank` เรียงคะแนนสูงสุดเป็นอันดับ 1

ผลหลักจัดอันดับได้ 68 จาก 101 สาย อีก 17 สายไม่มีคู่กล้อง
และ 16 สายมี site น้อยกว่า 3 จุด ทั้ง 33 สายยังคงมีแถวอยู่ในผลลัพธ์ ไม่ถูกแทนด้วยคะแนน 0
นโยบายสุดท้ายใช้คู่ที่ผ่านระยะ 50 ม. และแหล่ง geometry ที่ตรวจแล้ว หากไม่มีผล rejected
627 คู่มีคำตัดสินการใช้งานครบใน mapping_decisions.csv: 534 include_spatial_candidate และ 93 include_with_uncertainty
ผล screened_occ95 ซึ่งตัดคู่ unresolved ออกเป็น sensitivity และจัดอันดับได้ 54 สาย
การตัดสินใจใช้งานไม่ใช่การเปลี่ยนข้อเท็จจริงให้ mapping ได้รับการยืนยันภาคสนาม

## ความหมายคะแนน

นี่คือดัชนีการครอบครองภาพสัมพัทธ์ของ **จุดกล้องที่สังเกตตามสาย**
ไม่ได้วัดความเร็วหรือเวลารอป้าย และไม่ได้ประมาณระยะทางที่ไม่มีกล้อง
ไม่ควรเรียกอันดับว่า “สายที่เดินทางนานที่สุด” หรือบอกผลเป็นนาที
ไม่มี ground truth ความเร็ว/เวลาเดินทาง จึงไม่รายงาน MAE/RMSE/accuracy ของเวลาเดินทาง

1. ใช้ `occupancy_ratio` ของภาพจริงที่ readable และไม่มี missing/imputed เป็นผลหลัก
2. กล้องแต่ละตัวมี reference = percentile 95 ของ occupancy ภาพจริงในสัปดาห์นี้
3. `camera_score = 100 × clip(occupancy_ratio / reference, 0, 1)`
4. กล้องที่อยู่ใกล้กันจัดเป็น site; ทุกคู่ใน site ต้องห่างไม่เกิน 100 ม.
5. เฉลี่ยกล้องที่ใช้ได้ใน site แล้วเฉลี่ยทุก site ที่ใช้ได้ของสายใน time bin เดียวกัน
6. เฉลี่ย bin เป็นรายวัน/ช่วงเวลา แล้วเฉลี่ยวันที่ผ่านเกณฑ์เท่ากันสำหรับอันดับสัปดาห์

ค่า 100 หมายถึงภาพมี occupancy ใกล้หรือเกินภาพที่รถมากของกล้องนั้น ไม่ใช่ความจุถนนเต็ม 100%
การ normalize ช่วยลดผลมุมภาพ แต่ไม่ทำให้ปริมาณติดขัดสัมบูรณ์ระหว่างกล้องเทียบกันได้สมบูรณ์
ไม่ใช้ within-camera percentile rank เพราะค่าเฉลี่ยสัปดาห์จะใกล้ 50 เหมือนกันโดยนิยาม
reference ใช้สัปดาห์เดียวกับผลเพื่ออธิบายย้อนหลัง หากจะทำนายอนาคต ต้อง fit reference เฉพาะชุดฝึก

น้ำหนัก site เท่ากันเพื่อไม่ให้กล้องหลายตัว ณ จุดเดียวครองคะแนน ไม่มีน้ำหนักตามความยาวถนนหรือจำนวนเที่ยวรถ
กลุ่ม site เป็นเพียงการจัดตามพิกัด ยังไม่ใช่การยืนยันว่าทุกกล้องเห็นพื้นที่เดียวกัน
รวมทิศทางไว้ระดับ route เพราะไม่ทราบทิศกล้องหรือ ROI สำหรับแยกขาไป/ขากลับ

## เกณฑ์คุณภาพ

- calibration: อย่างน้อย 100 ภาพจริงจาก 3 วัน และ q95 > 0
- time bin: อย่างน้อย 2 site ที่ใช้ได้ และอย่างน้อย 2/3 ของ site ที่ mapping เลือกไว้
- การจัดอันดับ: มีอย่างน้อย 3 site
- รายวัน/ช่วงเวลา: score ใช้ได้อย่างน้อย 70% ของ bin ที่คาดหวังในช่วงนั้น
- รายสัปดาห์: มีอย่างน้อย 5 วันที่ผ่านเกณฑ์
- ค่าเปล่า = หลักฐานไม่พอ; ห้าม fillna(0) ก่อนสรุป
- `site_fraction` คือสัดส่วนจุดกล้องที่ใช้ได้ ไม่ใช่ร้อยละความยาวเส้นทางที่ครอบคลุม

เลือกช่วงเวลาเองอย่างชัดเจน: morning_06_09, daytime_09_16, evening_16_19, late_19_21 และ all_day
ช่วงเวลาซ้อนกันเฉพาะ all_day ซึ่งเป็นผลรวมสำหรับรายงาน ห้ามเอา all_day ไปนับซ้ำรวมกับอีกสี่ช่วง

## Mapping และข้อแก้ไขจากการตรวจเพิ่ม

627 คู่เดิมถูกคัดกรองเป็น 534 likely_match และ 93 uncertain ผลตรวจภาพใช้ภาพตัวอย่างหนึ่งภาพต่อกล้อง
คำว่า likely_match ไม่ใช่การรับรองจากมนุษย์ และ `uses_expressway` มีความหมายระดับทั้งสาย
คู่ 14 คู่ที่เคยเป็น likely_mismatch ถูกแก้เป็น uncertain เพราะทางยกระดับอาจเป็นสะพาน/ทางคู่ขนานที่ไม่ใช่ทางด่วน

ตรวจ geometry ต้นฉบับทั้ง 93 คู่แล้ว ระยะตรงกับผลเดิมภายใน 0.2 ม. แต่ไม่มีแกนความสูงทุกคู่
จึงไม่มีคู่ใดถูกอัปเกรดเป็น confirmed จากการตรวจระยะอย่างเดียว
ชื่อสถานที่อังกฤษของกล้อง 529, 572, 1188 ขัดกับภาษาไทย ใช้ `camera_id` เป็น key
รายละเอียดและลิงก์แผนที่ต้นฉบับอยู่ใน `analysis/camera_route_source_audit.csv`

สถานะ `confirmed`/`rejected`/`uncertain` ที่คนกรอกใน `analysis/camera_route_manual_check.csv`
มีสิทธิเหนือ AI ภายใต้เกณฑ์แหล่งเส้นทางและระยะ 50 ม.: confirmed อยู่ทั้ง primary/screened,
rejected ออกทุก scenario, uncertain อยู่ใน primary แต่ถูกตัดจาก screened sensitivity
สถานะ pending ทางหลักฐานไม่ขวางการคำนวณแล้ว เพราะคำตัดสินการใช้งานเก็บแยกชัดเจน
ใช้ข้อมูลภายในโปรเจกต์สำหรับผลนี้ ยังไม่มีหลักฐานระดับถนนภายนอกมายืนยันคู่ unresolved

## ไฟล์ส่งต่อและ grain

| ไฟล์ใน data/processed/modeling | หนึ่งแถวต่อ | ใช้ทำอะไร |
|---|---|---|
| route_scores_final.csv | route_id ครบ 101 สาย | ไฟล์สรุปหลัก มีอันดับ coverage จำนวนคู่ unresolved และธง sensitivity |
| mapping_decisions.csv | camera_id × route_id ครบ 627 คู่ | คำตัดสิน include/exclude เหตุผลและ flags แยกจากความแน่นอนของหลักฐาน |
| route_daily_scores.csv | scenario × route_id × date × period | ไฟล์หลักให้คนที่ 5 วิเคราะห์ความต่างระหว่างวันและช่วงเวลา |
| route_rankings.csv | scenario × route_id × period | อันดับสัปดาห์ ค่าเฉลี่ยวันและ SD ระหว่างวัน |
| route_time_scores.csv.gz | scenario × route_id × time_bin | time series 10 นาที; มี score_raw ก่อน gate และ score หลัง gate |
| route_time_profiles.csv | scenario × route_id × clock_time | รูปแบบเฉลี่ยตามเวลาและจำนวนวันที่มี score |
| route_coverage.csv | scenario × route_id | เหตุผลที่จัด/ไม่จัดอันดับ |
| score_sensitivity.csv | alternative_scenario × route_id | ผลเทียบเฉพาะ bin และชุดสายที่เทียบกันได้ |
| camera_calibration.csv | camera_id | reference q90/q95/q99, จำนวนภาพ/วันและ eligibility |
| camera_scores.csv.gz | camera_id × time_bin | trace คะแนนจาก occupancy; ผลหลักเฉพาะ observed |
| mapping_used.csv | camera_id × route_id | คู่ที่เลือก สถานะตรวจ site_id และ flags |
| route_site_overlap.csv | คู่ route_id_a × route_id_b ที่แชร์ site | ตรวจความไม่เป็นอิสระระหว่างสาย |
| model_metadata.json | หนึ่ง manifest | config ช่วงข้อมูล SHA256 แหล่งข้อมูลและจำนวนแถว |

CSV เป็น UTF-8 BOM; identifier route_id ควรอ่านเป็น string; เวลาเป็น local Asia/Bangkok ไม่ใช่ UTC
`score_raw` ยังอาจมีเพียงหนึ่ง site และห้ามใช้เป็นอันดับโดยข้าม quality gate
`std_daily_score` เป็น SD ระหว่างวันที่ผ่านเกณฑ์ ไม่ใช่ confidence interval หรือ standard error
`unresolved_pair_fraction` เป็นสัดส่วนคู่กล้องที่ unresolved ไม่ใช่ probability ว่าคะแนนผิดหรือสัดส่วนน้ำหนักจริง
`mapping_sensitivity_status` ในไฟล์ final: 49 สายเปลี่ยนอันดับไม่เกิน 5, 5 สายเปลี่ยนเกิน 5,
14 สายไม่มี screened comparison ที่ผ่านเกณฑ์ และ 33 สายไม่ถูกจัดอันดับ
ขีด 5 อันดับเป็นธงเพื่อช่วยอ่านผล ไม่ใช่การทดสอบนัยสำคัญ
อันดับในชุด common routes ของ sensitivity ไม่ใช่อันดับหลักในทั้ง 68 สาย

## Sensitivity ที่ต้องพิจารณา

| Scenario เปรียบเทียบกับ all_pairs_occ95 | เปลี่ยนอะไร | สายที่เทียบได้ | median / maximum absolute rank change |
|---|---|---|---|
| screened_occ95 | ตัดคู่ unresolved ออก | 54 | 0 / 15 |
| all_pairs_imputed_occ95 | เพิ่มข้อมูลที่ ETL interpolate | 68 | 0 / 1 |
| all_pairs_occ90 | เปลี่ยน denominator เป็น q90 | 68 | 3 / 14 |
| all_pairs_occ99 | เปลี่ยน denominator เป็น q99 | 68 | 3 / 17 |
| all_pairs_count95 | เปลี่ยน feature เป็นจำนวนรถ/q95 | 68 | 11.5 / 49 |

ผลไวต่อ feature และ reference จึงไม่ควรนำเสนออันดับติดกันว่าแตกต่างอย่างมีนัยสำคัญ
ตาราง sensitivity จับคู่ bin ที่ทั้งสอง scenarios ผ่านเกณฑ์ แล้ว rank ในชุดสายเดียวกัน
จึงอาจไม่เท่ากับการลบ rank ใน route_rankings.csv ซึ่งมีฐานวัน/ชุดสายต่างกัน
การเทียบนี้เป็น robustness check ไม่ใช่การประเมิน accuracy ของระดับรถติดจริง

## ข้อควรระวังในการอนุมานทางสถิติ

1. วิเคราะห์ paired daily scores เช่น ช่วงเย็นเทียบกลางวันในสายเดียวกัน พร้อมขนาดผลและกราฟ
2. ข้อมูล 10 นาทีมี autocorrelation; อย่าคิดว่าแต่ละแถวเป็นตัวอย่างอิสระ
3. หลายสายแชร์กล้อง/site กัน ทำให้คะแนนสัมพันธ์กันโดยโครงสร้าง ตรวจ route_site_overlap ก่อนสรุป
4. มีแค่ 7 วันและวันหยุดเพียง 2 วัน ผลไม่แทนฤดูกาลหรือกรุงเทพทั้งปี
5. หาก bootstrap ให้พิจารณา day-block resampling และระบุว่า 7 blocks มีข้อจำกัดมาก
6. ถ้าเทียบหลายสาย/หลายช่วง ต้องจัดการ multiple comparisons และไม่อ้างเหตุ–ผล
7. ดู sensitivity ของ mapping และ feature ทุกครั้งที่รายงาน “อันดับสูง/ต่ำ”
8. สายที่ใช้กล้องชุดเดียวกันอาจได้คะแนนและอันดับเท่ากัน เช่น 3-20E กับ 3-12E ในข้อมูลชุดนี้
   ห้ามตีความว่ารถสองสายใช้เวลาเดินทางเท่ากัน เพราะ score ถูกสร้างจากจุดสังเกตชุดเดียวกัน

ตัวอย่างอ่าน:

```python
import pandas as pd
daily = pd.read_csv('data/processed/modeling/route_daily_scores.csv', dtype={'route_id': str})
base = daily.query("scenario == 'all_pairs_occ95' and rank_eligible == True")
paired = base.pivot(index=['route_id','date'], columns='period', values='mean_score')
paired['evening_minus_daytime'] = paired['evening_16_19'] - paired['daytime_09_16']
```

## รันซ้ำ

รันจาก project root ด้วย Python environment ที่ใช้ทำงาน ข้อมูลต้นทางที่ต้องมีคือ:

- `data/processed/cleaned_dataset.csv`
- `data/processed/camera_route_mapping.csv`
- `data/processed/bus_routes.csv`
- `analysis/camera_route_ai_review.csv`
- `analysis/camera_route_manual_check.csv`

```powershell
python -m pip install -r analysis/requirements-modeling.txt
python analysis/build_modeling_notebook.py
```

หรือเปิด notebook แล้ว Run All โดยใช้ environment เดียวกัน
`python analysis/build_modeling_notebook.py` สร้าง notebook พร้อมผลรัน/กราฟฝังในไฟล์ใหม่
สคริปต์รันจาก project root ได้โดยตรง ไม่มีการเรียก API หรือส่งข้อมูลออกเครือข่าย
การรันนี้สร้าง/อัปเดตคะแนน กราฟ และ notebook ของคนที่ 4 จึงควรเก็บ notebook คนที่ 5 เป็นคนละไฟล์ตามชื่อที่เสนอไว้

## สิ่งที่ตรวจแล้ว

Notebook รันครบ: unique keys, score 0–100, NaN สำหรับข้อมูลไม่พอ, ไม่ rank สายที่มี <3 sites,
การหารศูนย์/ค่าขาดหาย และเทียบคะแนน route/time ตัวอย่างกับการคำนวณจาก cleaned_dataset โดยตรง
กราฟทั้ง 4 ภาพเปิดตรวจแล้ว ผลต่าง sensitivity ใช้ชุด bin และ route ที่ตรงกัน
ทดสอบ manual overrides ด้วยสถานะ rejected/uncertain/confirmed ในหน่วยความจำแล้ว โดยไม่แก้ไฟล์ข้อมูลจริง
ไม่ได้ประเมินความแม่นยำของ YOLO เพิ่ม และไม่ได้อ้างว่าระดับถนนตรงกันครบ 627 คู่
