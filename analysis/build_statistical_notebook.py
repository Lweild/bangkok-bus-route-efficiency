"""Build and execute analysis/statistical_insights.ipynb (person 5) with the local Python environment.

Run from the repository root:  python analysis/build_statistical_notebook.py
Same approach as build_modeling_notebook.py: plain notebook v4 JSON, cells executed in-process,
outputs (tables, printed numbers, figures) embedded. No Jupyter service or network needed.
"""
import base64
import contextlib
import io
import json
import os
import platform
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CELLS = []


def md(text):
    CELLS.append(dict(cell_type="markdown", metadata={}, source=text.strip("\n").splitlines(True)))


def code(text):
    CELLS.append(dict(cell_type="code", metadata={}, source=text.strip("\n").splitlines(True),
                      execution_count=None, outputs=[]))


md("""
# Statistical Insights: Route Congestion Score (คนที่ 5)

ข้อมูล 25–31 สิงหาคม 2026 · 06:00–20:50 Asia/Bangkok · ต่อจากผลของคนที่ 4 (`data/processed/modeling/`)

**คำถามหลัก:** สายรถเมล์ใดผ่านจุดกล้องที่หนาแน่นสัมพัทธ์สูง แน่นช่วงเวลาใด และข้อสรุปนั้นเชื่อได้แค่ไหน

1. สายไหนคะแนนสูงหรือต่ำ และแน่นสม่ำเสมอหรือแน่นเฉพาะบางช่วง
2. รูปแบบของเช้า กลางวัน เย็น และค่ำต่างกันอย่างไร
3. ช่วงเย็นแน่นกว่ากลางวันกี่คะแนน (เทียบแบบจับคู่ในสายเดียวกันและวันเดียวกัน)
4. วันธรรมดากับเสาร์–อาทิตย์ต่างกันอย่างไร (เชิงพรรณนา)
5. ข้อสรุปยังอยู่ไหมเมื่อเปลี่ยนสมมติฐาน และสายใดใช้กล้องชุดเดียวกัน

**ขอบเขตการตีความ:** คะแนนคือ *ความหนาแน่นสัมพัทธ์ ณ จุดกล้องที่สายผ่าน* (relative occupancy score)
ไม่ใช่ความเร็ว เวลาเดินทาง หรือความแออัดทั้งเส้นทาง และไม่ใช้สรุปเหตุ–ผล

**กติกาทางสถิติ:**
- ผลหลัก = `scenario=all_pairs_occ95` และ `rank_eligible=True` ส่วน scenario อื่นใช้เป็น robustness check เท่านั้น
- หน่วยวิเคราะห์ = สาย × วัน (ใช้ `eligible_score` รายวันรายช่วง) ไม่ใช้แถวราย 10 นาทีเป็นตัวอย่างอิสระ
- ความไม่แน่นอน = 95% CI แบบ day-block bootstrap (สุ่มทั้งวันซ้ำ, 5,000 รอบ, seed คงที่)
  เพราะสายในวันเดียวกันใช้กล้องร่วมกันและไม่อิสระต่อกัน มีได้มากสุด 7 blocks
- ไม่รายงาน p-value แต่รายงานขนาดผลและ CI แทน สำหรับ 4 คู่เปรียบเทียบหลักมี CI แบบ Bonferroni (α = 0.05/4) ด้วย
- ค่าที่หายไปคงเป็นค่าว่าง ไม่เติม 0 · การเทียบวันธรรมดากับวันหยุดเป็นเชิงพรรณนา (5 วันกับ 2 วัน)
""")

code("""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
ROOT = Path.cwd()
if not (ROOT / 'data/processed/modeling/route_scores_final.csv').exists():
    ROOT = ROOT.parent
if not (ROOT / 'data/processed/modeling/route_scores_final.csv').exists():
    raise RuntimeError('Run from the repository root or analysis/')
sys.path.insert(0, str(ROOT / 'analysis'))
import statistical_insights as si
import base64
pd.set_option('display.max_columns', 40); pd.set_option('display.width', 200)

def show(df):
    display({'text/html': df.to_html(index=False, na_rep='—'), 'text/plain': df.to_string(index=False)}, raw=True)

def fig(name):
    display({'image/png': base64.b64encode((si.FIG / name).read_bytes()).decode('ascii'), 'text/plain': name}, raw=True)

res = si.run()
print('CSV ->', si.OUT.relative_to(ROOT)); print('PNG ->', si.FIG.relative_to(ROOT))
for f in res['figures']: print('  ', f.name)
""")

md("""
## 0. ข้อมูลและจำนวนตัวอย่างจริง

จำนวนตัวอย่างนับเป็นสาย สาย × วัน หรือวัน ตามหน่วยของแต่ละการวิเคราะห์ ไม่ใช่จำนวนแถวรวม
""")
code("""
show(res['sample_sizes'])
cov = res['coverage']
print('ช่วงที่มีสายได้คะแนนน้อยกว่าครึ่ง (ข้อมูลขาด):')
show(cov[cov.routes_with_score < cov.routes_expected / 2])
""")
md("""
เช้าวันที่ 27 ส.ค. (06–09) กล้องเกือบทั้งหมดล่ม จึงไม่มีสายใดผ่านเกณฑ์ coverage 70%
การเปรียบเทียบที่ใช้ช่วงเช้าจึงเหลือ 6 วัน ค่าที่หายไปไม่ถูกเติมเป็น 0
""")

md("## 1. ภาพรวม: สายคะแนนสูงและต่ำ")
code("""
rs = res['route_summary']
cols = ['rank_all_day','route_label','origin_th','destination_th','score_all_day','sd_between_days','cv_pct',
        'eligible_days','n_sites_expected','n_unresolved_pairs','peak_period','top10_in_n_alternatives',
        'mapping_sensitivity_status','identical_site_group']
ranked = rs[rs.rank_all_day.notna()]
print(f'จัดอันดับได้ {len(ranked)} จาก {len(rs)} สาย · คะแนนทั้งวัน: ต่ำสุด {ranked.score_all_day.min():.1f}, '
      f'มัธยฐาน {ranked.score_all_day.median():.1f}, สูงสุด {ranked.score_all_day.max():.1f}')
print('Top 10'); show(ranked[cols].head(10).round(2))
print('Bottom 10'); show(ranked[cols].tail(10).round(2))
print('สายที่ใช้จุดกล้องชุดเดียวกันทั้งหมด (Jaccard = 1) ต้องรายงานเป็นกลุ่มเดียว')
show(res['identical_groups'])
""")
md("""
- `sd_between_days` คือ SD ระหว่างวันที่ผ่านเกณฑ์ ใช้อธิบายความผันผวน ไม่ใช่ confidence interval
- `top10_in_n_alternatives` = จำนวน scenario ทางเลือก (จาก 5) ที่สายยังอยู่ Top 10 ในชุดสายที่เทียบกันได้
- อันดับที่ห่างกันไม่กี่อันดับไม่ควรสรุปว่าต่างกันจริง (ดูส่วนที่ 4)
""")

md("## 2. รูปแบบตามช่วงเวลา")
code("""
show(res['period_summary'].round(2))
fig('fig1_daily_profile.png'); fig('fig2_period_comparison.png')
print('รูปแบบรายสาย: จำนวนสายตามช่วงที่พีค'); print(ranked.peak_period.value_counts().to_string())
print(f'ช่วงห่าง (ช่วงสูงสุด − ต่ำสุด) มัธยฐาน {ranked.period_range.median():.1f} คะแนน · '
      f'สายที่ช่วงห่าง ≤ 8 คะแนน: {(ranked.period_range <= 8).sum()} สาย')
""")

md("""
## 3. เปรียบเทียบแบบจับคู่ (สายเดียวกัน วันเดียวกัน)

ผลต่าง = คะแนนช่วง A − ช่วง B ของสายเดียวกันในวันเดียวกัน ใช้เฉพาะคู่ที่ทั้งสองช่วงผ่านเกณฑ์
`effect_size_dz` = ค่าเฉลี่ยผลต่าง ÷ SD ของผลต่าง
""")
code("""
p = res['paired']
keep = ['period_a','period_b','day_filter','n_pairs','n_routes','n_days','mean_diff','median_diff','ci95_low',
        'ci95_high','ci_bonferroni_low','ci_bonferroni_high','effect_size_dz','pct_pairs_a_higher','routes_a_higher']
print('ผลหลัก ทุกวัน')
show(p[(p.scenario==si.PRIMARY)&(p.day_filter=='all')][keep].round(2))
print('ผลหลัก แยกวันธรรมดา/วันหยุด (วันหยุดมี 2 blocks จึงไม่คำนวณ CI)')
show(p[(p.scenario==si.PRIMARY)&(p.day_filter!='all')][keep].round(2))
fig('fig3_evening_minus_daytime_by_day.png')
print('ค่าเฉลี่ยรายวันของ เย็น − กลางวัน')
show(res['paired_daily'].query("period_a=='evening_16_19' and period_b=='daytime_09_16'").round(2))
""")

md("### วันธรรมดา vs เสาร์–อาทิตย์ (เชิงพรรณนา)")
code("""
show(res['weekday_weekend'].round(2))
fig('fig4_weekday_vs_weekend.png')
""")

md("""
## 4. ความทนทานของข้อสรุป (sensitivity) และกล้องที่ใช้ร่วมกัน

ใช้ `score_sensitivity.csv` ของคนที่ 4 ซึ่งเทียบอันดับบน bin และชุดสายที่ตรงกัน และคำนวณผลจับคู่ซ้ำในทุก scenario
""")
code("""
show(res['rank_robustness'].round(3))
fig('fig6_top_routes_rank_robustness.png')
print('ผล เย็น − กลางวัน ในทุก scenario')
show(p[(p.period_a=='evening_16_19')&(p.period_b=='daytime_09_16')&(p.day_filter=='all')][['scenario']+keep[3:]].round(2))
fig('fig5_evening_effect_robustness.png')
print('สายที่อันดับเปลี่ยน > 5 เมื่อตัดคู่กล้อง–สายที่ไม่แน่นอน (screened_occ95)')
show(ranked[ranked.mapping_sensitivity_status=='rank_changes_over_5'][['rank_all_day','route_label','score_all_day','n_unresolved_pairs','rank_shift_screened_occ95']])
print('ทางด่วน (ค่าระดับสาย, เชิงพรรณนา)'); show(res['expressway'].round(2))
""")

md("## 5. ตรวจความถูกต้อง")
code("""
daily = pd.read_csv(si.MOD/'route_daily_scores.csv', dtype={'route_id':str})
final = pd.read_csv(si.MOD/'route_scores_final.csv', dtype={'route_id':str})
# 1) independent recomputation of the headline paired difference from the raw handoff file
b = daily.query("scenario=='all_pairs_occ95' and rank_eligible")
w = b.pivot_table(index=['route_id','date'], columns='period', values='eligible_score')
d = (w['evening_16_19'] - w['daytime_09_16']).dropna()
head = p.query("scenario=='all_pairs_occ95' and period_a=='evening_16_19' and period_b=='daytime_09_16' and day_filter=='all'").iloc[0]
assert len(d) == head.n_pairs and np.isclose(d.mean(), head.mean_diff)
# 2) missing stays missing: no zero-filled scores, and 27 Aug morning has no eligible scores
assert (b.eligible_score.dropna() > 0).all()
assert b.query("date=='2026-08-27' and period=='morning_06_09'").eligible_score.isna().all()
# 3) route summary is the full catalogue with unique keys; ranks match person 4
assert len(rs) == len(final) and not rs.route_id.duplicated().any()
m = rs.merge(final[['route_id','rank']], on='route_id')
assert (m.rank_all_day.fillna(-1) == m['rank'].fillna(-1)).all()
# 4) identical-site groups really have identical scores
for g in res['identical_groups'].itertuples():
    sc = rs.set_index('route_id').loc[g.route_ids.split('+'), 'score_all_day']
    assert sc.isna().all() or sc.nunique() == 1
# 5) bootstrap is reproducible
assert np.isclose(si.paired_contrast(si.wide_daily(daily, pd.read_csv(si.MOD/'route_rankings.csv', dtype={'route_id':str}), si.PRIMARY),
                                     'evening_16_19','daytime_09_16')[0]['ci95_low'], head.ci95_low)
print('PASS: paired difference recomputed independently, no zero-filled scores, 27 Aug morning gap kept missing, '
      'route catalogue complete and ranks match person 4, identical-site groups consistent, bootstrap reproducible')
""")

md("""
## 6. สรุป Insights

รายละเอียด ตัวเลข และข้อจำกัดของแต่ละข้ออยู่ใน `analysis/INSIGHTS_REPORT.md`

1. **ช่วงเย็น 16–19 เป็นช่วงที่หนาแน่นสัมพัทธ์สูงสุดของวัน**: มัธยฐาน 49.9 คะแนน เทียบกับกลางวัน 44.9, เช้า 38.2, ค่ำ 35.5 และ 56/68 สายพีคช่วงเย็น
2. **เย็นสูงกว่ากลางวัน +5.3 คะแนนในสายและวันเดียวกัน** [95% CI +2.7, +7.7] แต่มาจากวันธรรมดา (+7.3) วันหยุดเกือบไม่ต่าง (+0.6)
   ผลคงอยู่ใน scenario แบบ occupancy ทุกแบบ แต่หายไปเมื่อใช้จำนวนรถ (−0.6) จึงขึ้นกับตัวชี้วัด
3. **เสาร์–อาทิตย์หนาแน่นสัมพัทธ์ต่ำกว่าวันธรรมดาทุกช่วง** ต่างมากที่สุดช่วงเช้า (−18.3) ทั้งวัน −8.8 และ 0/68 สายที่วันหยุดสูงกว่า (เชิงพรรณนา, 2 วันหยุด)
4. **กลุ่มสายคะแนนสูงค่อนข้างนิ่งเมื่อเปลี่ยน mapping หรือ reference** Top 10 คงอยู่ 10/10 เมื่อตัดคู่ไม่แน่นอน และ 8/10 เมื่อใช้ q90/q99
   สายแกนกลางคือ 59 (1-8) ที่อยู่ Top 10 ครบ 5 scenario และ 102/180 (กล้องชุดเดียวกัน), 111 (4-20), 25 (3-7E), 59 (1-7E), 13 (3-38), 191 (2-51) ที่อยู่ ≥4 scenario
5. **อันดับขึ้นกับตัวชี้วัดมาก** เมื่อใช้จำนวนรถแทน occupancy, Spearman ρ = 0.60, median |Δrank| = 11.5 และ Top 10 เหลือ 4/10
   จึงนำเสนออันดับเป็น "relative occupancy" เท่านั้น และนำเสนอเป็นกลุ่ม ไม่ใช่อันดับเดี่ยว
""")

md("""
## 7. ส่งต่อคนที่ 6 (Dashboard) และคนทำสไลด์

- ตารางหลักสำหรับ dashboard: `data/processed/statistics/route_summary.csv` (1 แถวต่อสาย ครบ 101 สาย) กรอง `rank_all_day` ไม่ว่างเมื่อแสดงอันดับ
- กราฟรายเวลา: `time_profile_summary.csv` · ช่วงเวลา: `period_summary.csv` · จับคู่: `paired_period_differences.csv` กรอง `scenario=all_pairs_occ95`
- คำอธิบายทุกไฟล์และคอลัมน์: `data/processed/statistics/README.md`
- กราฟพร้อมใช้ในสไลด์: `analysis/statistical_figures/`
- ห้ามใช้คำว่า "ใช้เวลาเดินทางนานที่สุด" หรือ "ช้าที่สุด" ให้ใช้ "คะแนนความหนาแน่นสัมพัทธ์ ณ จุดกล้อง"
""")

def build():
    os.chdir(ROOT)
    scope = {"__name__": "__notebook__"}
    count = 0
    for cell in CELLS:
        if cell["cell_type"] != "code":
            continue
        count += 1
        outputs = []

        def display(data, raw=False):
            flush()  # keep printed text and tables in their original order
            outputs.append(dict(output_type="display_data", data=data, metadata={}))

        stdout = io.StringIO()

        def flush():
            text = stdout.getvalue()
            if text:
                outputs.append(dict(output_type="stream", name="stdout", text=text.splitlines(True)))
                stdout.seek(0)
                stdout.truncate()

        scope["display"] = display
        with contextlib.redirect_stdout(stdout):
            exec(compile("".join(cell["source"]), f"notebook_cell_{count}", "exec"), scope)
        flush()
        cell["outputs"] = outputs
        cell["execution_count"] = count
        cell["id"] = f"code-{count}"
        print(f"Executed cell {count}")
    for i, cell in enumerate(CELLS):
        cell.setdefault("id", f"cell-{i}")
    nb = dict(nbformat=4, nbformat_minor=5, cells=CELLS,
              metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                        "language_info": {"name": "python", "version": platform.python_version()}})
    path = ROOT / "analysis" / "statistical_insights.ipynb"
    path.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Saved executed notebook:", path.relative_to(ROOT))


if __name__ == "__main__":
    build()
