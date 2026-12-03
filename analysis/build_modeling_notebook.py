"""Build and execute the deliverable notebook with the local Python environment.
Uses standard notebook v4 JSON, no Jupyter service or external API is needed.
"""
import contextlib
import io
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CELLS = []


def md(text):
    CELLS.append(dict(cell_type='markdown',metadata={},source=text.splitlines(True)))


def code(text):
    CELLS.append(dict(cell_type='code',metadata={},source=text.splitlines(True),execution_count=None,outputs=[]))


md('''# Route Congestion Score — คนที่ 4

ข้อมูลวันที่ 25–31 สิงหาคม 2026 เวลา 06:00–20:50 Asia/Bangkok

คำถาม: ในช่วงเวลาที่สังเกต กลุ่มจุดกล้องตามสายรถเมล์ใดมีระดับการครอบครองภาพสูงเมื่อเทียบกับภาพที่รถมากของกล้องนั้น?
ผลเป็นดัชนีเชิงพรรณนาบนจุดที่มีการสังเกต ไม่ใช่ความเร็ว นาทีเดินทาง หรือหลักฐานรถติดตลอดทั้งเส้นทาง
งานนี้ไม่มีข้อมูล GPS/เวลาเดินทางสำหรับฝึกหรือทดสอบโมเดลทำนาย และไม่มี ground truth ของรถติด

รันทุกเซลล์จาก repo root หรือโฟลเดอร์ analysis ได้ ด้วย Python ที่มี pandas, numpy, matplotlib
''')
code('''from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
ROOT = Path.cwd()
if not (ROOT / 'data/processed/cleaned_dataset.csv').exists():
    ROOT = ROOT.parent
if not (ROOT / 'data/processed/cleaned_dataset.csv').exists():
    raise RuntimeError('Run from repository root or analysis/')
sys.path.insert(0, str(ROOT / 'analysis'))
from route_congestion_model import run, scale_score, assign_sites, PRIMARY_SCENARIO
metadata = run()
OUT = ROOT / 'data/processed/modeling'
''')
md('''## ข้อมูลและการควบคุมคุณภาพ

- ผลหลักใช้ภาพจริงที่ readable, ไม่ใช่ missing/imputed และ occupancy อยู่ใน [0,1]
- ไม่เปลี่ยนภาพที่ใช้ไม่ได้เป็นรถ 0 คัน และไม่สร้างข้อมูลเวลาหรือกล้องที่ไม่มีหลักฐาน
- กล้องต้องมีอย่างน้อย 100 ภาพจริงจากอย่างน้อย 3 วัน และ percentile 95 ของ occupancy มากกว่า 0
- mapping หลักใช้ทุกคู่ที่ผ่านแหล่งเส้นทางที่ตรวจสอบแล้วและระยะ 50 ม. โดยไม่มีผล rejected
- ตัดสินใจใช้ 93 คู่พร้อมธง unresolved เพราะยังไม่มีหลักฐานว่าจับคู่ผิด; ตัดออกใน sensitivity เท่านั้น
- การตัดสินใจใช้ข้อมูลอยู่ใน mapping_decisions.csv แยกจากการยืนยันว่าถนนระดับเดียวกัน
- 93 คู่ยังไม่ยืนยันระดับถนน การทบทวน geometry พบระยะตรงผลเดิม แต่ไม่มีความสูงหรือทิศมุมกล้อง
- 14 คู่ที่เคยตั้งธง likely_mismatch ถูกปรับเป็น uncertain: ทางยกระดับไม่จำเป็นต้องเป็นทางด่วน
''')
code('''calibration = pd.read_csv(OUT/'camera_calibration.csv', dtype={'camera_id':str})
coverage = pd.read_csv(OUT/'route_coverage.csv', dtype={'route_id':str})
print(calibration[['n_observed','n_days','occ_q95']].describe().to_string())
print(coverage.loc[coverage.scenario.eq(PRIMARY_SCENARIO), 'ranking_status'].value_counts().to_string())
''')
md('''## นิยามคะแนนและขอบเขต

ให้ q95(c) เป็น percentile 95 ของ occupancy จากภาพจริงของกล้อง c ในสัปดาห์นี้

**camera_score(c,t) = 100 × clip(occupancy(c,t) / q95(c), 0, 1)**

100 หมายถึงเข้าใกล้/เกินภาพที่มี occupancy สูงของกล้องนั้น ไม่ได้แปลว่าใช้ความจุถนนเต็ม 100%
การปรับนี้ช่วยลดความต่างของมุมภาพ แต่ไม่ทำให้เปรียบเทียบความติดขัดสัมบูรณ์ข้ามกล้องได้
ไม่ใช้ percentile rank รายภาพ เพราะเมื่อเฉลี่ยตลอดสัปดาห์แต่ละกล้องจะมีค่าใกล้ 50 โดยนิยาม

รวมกล้องใกล้กันเป็น site โดยทุกคู่ใน site ห่างไม่เกิน 100 ม. เพื่อไม่ให้จุดที่มีกล้องหลายตัวมีน้ำหนักเกิน
คะแนน site คือค่าเฉลี่ยกล้องที่ใช้ได้ แล้วคะแนนสายคือค่าเฉลี่ย site ที่ใช้ได้ในเวลาเดียวกัน
ไม่มีการกระจายคะแนนกล้องแทนระยะทางที่ไม่ได้สังเกต และไม่อ้างว่าแยกขาไป/ขากลับได้ เพราะไม่มี field of view

time bin ต้องมีอย่างน้อย 2 site และครอบคลุมอย่างน้อย 2/3 ของ site ที่ mapping เลือกไว้
สายที่จัดอันดับต้องมีอย่างน้อย 3 site, แต่ละวัน/ช่วงเวลามี bin ใช้ได้อย่างน้อย 70%, และสรุปสัปดาห์มีอย่างน้อย 5 วัน
ค่าเฉลี่ยสัปดาห์ถ่วงแต่ละวันที่ผ่านเกณฑ์เท่ากัน ค่าเปล่าคือข้อมูลไม่พอ ไม่ใช่ score 0

Calibration ใช้สัปดาห์เดียวกับรายงานเพื่อการอธิบายย้อนหลัง จึงไม่ใช่การประเมินทำนายข้อมูลใหม่
''')
code('''rankings = pd.read_csv(OUT/'route_rankings.csv', dtype={'route_id':str})
baseline = rankings.loc[(rankings.scenario==PRIMARY_SCENARIO) & (rankings.period=='all_day') & rankings.rank_eligible].sort_values('rank')
print(baseline[['route_id','mean_daily_score','std_daily_score','eligible_days','n_sites_expected','rank']].head(15).to_string(index=False))
final = pd.read_csv(OUT/'route_scores_final.csv',dtype={'route_id':str})
print(final.loc[final.rank_eligible,'mapping_sensitivity_status'].value_counts().to_string())
''')
md('''## รูปแบบตามเวลาและความไวต่อสมมติฐาน

เปรียบเทียบ 6 scenarios: all_pairs occupancy q95 (หลัก), ตัดคู่ที่ยังไม่ยืนยัน, รวม imputed,
เปลี่ยน reference เป็น q90/q99 และใช้จำนวนรถแทน occupancy
ตาราง sensitivity ใช้เฉพาะ bin ที่ทั้งสอง scenarios ผ่านเกณฑ์ และจัดอันดับในชุดสายเดียวกัน
การเปลี่ยนอันดับมากแสดงว่าคำตอบขึ้นกับสมมติฐาน ไม่ใช่หลักฐาน accuracy ของโมเดล
ช่วงเวลาเลือกชัดเจน: 06–09, 09–16, 16–19, 19–21 เพื่อไม่ใช้ป้าย night ที่ต้นทางให้ช่วง 06:00
''')
code('''sensitivity = pd.read_csv(OUT/'score_sensitivity.csv', dtype={'route_id':str})
eligible = sensitivity.loc[sensitivity.comparison_eligible]
summary = eligible.groupby('alternative_scenario').agg(routes=('route_id','size'), median_rank_change=('rank_shift',lambda s:s.abs().median()), max_rank_change=('rank_shift',lambda s:s.abs().max()), mean_score_delta=('paired_delta','mean'))
print(summary.to_string())
''')
code('''from plot_route_scores import run as make_figures
make_figures()
import base64
for filename in ['route_ranking.png','daily_profiles.png','observed_coverage.png','mapping_sensitivity.png']:
    content = (ROOT/'analysis/modeling_figures'/filename).read_bytes()
    display({'image/png':base64.b64encode(content).decode('ascii')}, raw=True)
''')
md('''## ตรวจผลคำนวณ

ตรวจ key, ค่าว่าง, ขอบเขต score, การเก็บสายที่ไม่มีข้อมูล และคำนวณคะแนนหนึ่ง route/time
จาก cleaned_dataset และ mapping โดยตรง เทียบผลส่งออก เพื่อจับความผิดพลาดจาก join/การรวม site
''')
code('''times = pd.read_csv(OUT/'route_time_scores.csv.gz',dtype={'route_id':str})
assert not times.duplicated(['scenario','route_id','time_bin']).any()
assert times.score.dropna().between(0,100).all()
assert times.loc[times.n_sites_expected.eq(0),'score'].isna().all()
assert times.loc[times.n_sites_expected.lt(3),'rank'].isna().all()
v = scale_score(pd.Series([0.,.25,.5,1.,np.nan]),pd.Series([.5]*5))
np.testing.assert_allclose(v.iloc[:4],[0,50,100,100]); assert pd.isna(v.iloc[4])
assert pd.isna(scale_score(pd.Series([0.]),pd.Series([0.])).iloc[0])
raw = pd.read_csv(ROOT/'data/processed/cleaned_dataset.csv',dtype={'camera_id':str})
mapping = pd.read_csv(OUT/'mapping_used.csv',dtype={'camera_id':str,'route_id':str})
assert mapping.loc[mapping.match_status.eq('rejected'),'included_all'].eq(False).all()
assert mapping.loc[~mapping.source_eligible,'included_all'].eq(False).all()
assert mapping.loc[mapping.unresolved_flag,'usage_decision'].eq('include_with_uncertainty').all()
unresolved_routes = mapping.loc[mapping.unresolved_flag,'route_id']
sample = times.loc[(times.scenario==PRIMARY_SCENARIO) & times.rank_eligible & times.route_id.isin(unresolved_routes)].iloc[0]
subset = mapping.loc[(mapping.route_id==sample.route_id) & mapping.included_all,['camera_id','site_id']]
inputs = raw.loc[(raw.time_bin==sample.time_bin) & raw.is_readable & ~raw.is_imputed & ~raw.is_missing].merge(subset,on='camera_id').merge(calibration,on='camera_id')
inputs['independent_score'] = np.minimum(100,100*inputs.occupancy_ratio/inputs.occ_q95)
expected = inputs.groupby('site_id').independent_score.mean().mean()
np.testing.assert_allclose(expected,sample.score,atol=1e-4)
assert not final.duplicated('route_id').any()
assert len(final)==len(raw_routes := pd.read_csv(ROOT/'data/processed/bus_routes.csv').route_id.unique())
print('PASS: unique keys, score bounds, missingness, rank gates, mapping decisions, complete route catalogue and independent aggregation of an unresolved-pair route')
''')
md('''## ส่งต่อคนที่ 5

ใช้ `route_scores_final.csv` เป็นสรุปอันดับหลักครบทุกสาย และ route_daily_scores.csv โดยเลือก scenario=all_pairs_occ95 และ rank_eligible=True
ข้อมูล 10 นาทีมี autocorrelation; อย่าถือทุก bin เป็นตัวอย่างอิสระ
หลายสายใช้กล้อง/site เดียวกัน ตรวจ `route_site_overlap.csv` ก่อนทดสอบความต่างระหว่างสาย
มีแค่ 7 วัน จึงไม่อ้างผลทั้งปีหรือเหตุ–ผล หากทำ bootstrap ให้ resample เป็นกลุ่มวันและรายงานข้อจำกัด n=7
วันหยุดมีเพียง 2 วัน; หลีกเลี่ยงข้อสรุปหนักแน่นจาก p-value และต้องจัดการ multiple comparisons เมื่อเทียบหลายสาย
ใช้ sensitivity ประกอบทุกข้อสรุปอันดับ โดยเฉพาะสายที่เปลี่ยนอันดับมากเมื่อตัด mapping ที่ยังไม่ยืนยัน หรือไม่มี screened comparison ที่ผ่านเกณฑ์

แหล่งข้อมูลและค่า config/sha256 อยู่ใน `model_metadata.json`; grain และคำอธิบายไฟล์อยู่ใน `PERSON5_HANDOFF.md`
สถานะ mapping ยังไม่ใช่ human ground truth และคะแนนไม่สามารถแปลงเป็นนาทีโดยไม่มีข้อมูลการเดินทางจริง
''')


def build():
    os.chdir(ROOT)
    scope = {'__name__':'__notebook__'}
    count = 0
    for cell in CELLS:
        if cell['cell_type'] != 'code':continue
        count += 1
        outputs = []
        def display(data, raw=False):
            outputs.append(dict(output_type='display_data',data=data,metadata={}))
        scope['display'] = display
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            exec(compile(''.join(cell['source']),f'notebook_cell_{count}','exec'),scope)
        if stdout.getvalue():outputs.insert(0,dict(output_type='stream',name='stdout',text=stdout.getvalue().splitlines(True)))
        cell['outputs'] = outputs
        cell['execution_count'] = count
        cell['id'] = f'code-{count}'
        print(f'Executed cell {count}')
    for i,cell in enumerate(CELLS):cell.setdefault('id',f'cell-{i}')
    notebook=dict(nbformat=4,nbformat_minor=5,cells=CELLS,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':__import__('platform').python_version()}})
    notebook['metadata']['model_provenance'] = scope['metadata']
    path=ROOT/'analysis/route_congestion_model.ipynb'
    path.write_text(json.dumps(notebook,ensure_ascii=False,indent=1),encoding='utf-8')
    print('Saved executed notebook:',path)


if __name__=='__main__':build()
