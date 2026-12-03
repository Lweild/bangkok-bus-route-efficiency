"""Person 5: statistical analysis of person 4's route congestion scores; local files only.

Run from the repository root:  python analysis/statistical_insights.py
(or through the notebook: python analysis/build_statistical_notebook.py)

Inputs : data/processed/modeling/*.csv (person 4) and data/processed/bus_routes.csv (person 3)
Outputs: data/processed/statistics/*.csv  +  analysis/statistical_figures/*.png
Dependencies: numpy, pandas, matplotlib.

Rules followed (see analysis/PERSON5_HANDOFF.md):
- primary result = scenario all_pairs_occ95, routes with rank_eligible=True;
  other scenarios are robustness checks only
- the unit of analysis is a route-day (paired periods within the same route and date);
  10-minute rows are never treated as independent samples
- uncertainty = day-block bootstrap (7 days at most), because routes on the same day share cameras
- missing scores stay missing (never 0); weekday/weekend is descriptive only (5 vs 2 days)
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MOD = ROOT / "data" / "processed" / "modeling"
OUT = ROOT / "data" / "processed" / "statistics"
FIG = ROOT / "analysis" / "statistical_figures"

PRIMARY = "all_pairs_occ95"
ALTERNATIVES = ["screened_occ95", "all_pairs_imputed_occ95", "all_pairs_occ90",
                "all_pairs_occ99", "all_pairs_count95"]
SCENARIOS = [PRIMARY] + ALTERNATIVES
PERIODS = ["morning_06_09", "daytime_09_16", "evening_16_19", "late_19_21"]
PERIOD_TH = {"morning_06_09": "เช้า 06–09", "daytime_09_16": "กลางวัน 09–16",
             "evening_16_19": "เย็น 16–19", "late_19_21": "ค่ำ 19–21", "all_day": "ทั้งวัน"}
# primary paired contrasts (A - B); a Bonferroni-adjusted CI is reported across these four
CONTRASTS = [("evening_16_19", "daytime_09_16"), ("morning_06_09", "daytime_09_16"),
             ("evening_16_19", "morning_06_09"), ("late_19_21", "daytime_09_16")]
WEEKEND = {"2026-08-29", "2026-08-30"}            # Sat, Sun; the other 5 days are Tue-Fri + Mon
N_BOOT = 5000
SEED = 20260825
MIN_BLOCKS_FOR_CI = 4
RANK_SHIFT_FLAG = 5
TOP_K = 10


# ---------------------------------------------------------------- loading
def load():
    rd = lambda n, **k: pd.read_csv(MOD / n, dtype={"route_id": str, "route_id_a": str,
                                                    "route_id_b": str}, **k)
    d = dict(final=rd("route_scores_final.csv"), rankings=rd("route_rankings.csv"),
             daily=rd("route_daily_scores.csv"), profiles=rd("route_time_profiles.csv"),
             sens=rd("score_sensitivity.csv"), overlap=rd("route_site_overlap.csv"))
    br = pd.read_csv(ROOT / "data/processed/bus_routes.csv", dtype={"route_id": str},
                     usecols=["route_id", "source_th", "destination_th", "uses_expressway",
                              "length_km", "is_main_direction"])
    d["meta"] = (br[br.is_main_direction].groupby("route_id")
                 .agg(origin_th=("source_th", "first"), destination_th=("destination_th", "first"),
                      uses_expressway=("uses_expressway", "max"), length_km=("length_km", "max")))
    d["daily"]["is_weekend"] = d["daily"]["date"].isin(WEEKEND)
    return d


def eligible_routes(rankings, scenario):
    r = rankings[(rankings.scenario == scenario) & (rankings.period == "all_day") & rankings.rank_eligible]
    return set(r.route_id)


def wide_daily(daily, rankings, scenario):
    """route_id x date rows, one column per period, eligible_score only (NaN = not enough evidence)."""
    d = daily[(daily.scenario == scenario) & daily.route_id.isin(eligible_routes(rankings, scenario))]
    w = d.pivot_table(index=["route_id", "date"], columns="period", values="eligible_score")
    return w.reset_index()


# ---------------------------------------------------------------- statistics helpers
def day_block_bootstrap(diffs, dates, alpha=0.05, rng=None):
    """Pooled mean of route-day differences, resampling whole days with replacement."""
    g = pd.DataFrame({"d": diffs, "date": dates}).groupby("date")["d"]
    sums, ns = g.sum().to_numpy(), g.count().to_numpy()
    k = len(sums)
    if k < MIN_BLOCKS_FOR_CI:
        return np.nan, np.nan
    rng = rng or np.random.default_rng(SEED)
    idx = rng.integers(0, k, size=(N_BOOT, k))
    est = sums[idx].sum(1) / ns[idx].sum(1)
    return tuple(np.quantile(est, [alpha / 2, 1 - alpha / 2]))


def paired_contrast(w, a, b, day_filter="all"):
    x = w[["route_id", "date", a, b]].dropna()
    if day_filter == "weekday":
        x = x[~x.date.isin(WEEKEND)]
    elif day_filter == "weekend":
        x = x[x.date.isin(WEEKEND)]
    diff = x[a] - x[b]
    out = dict(period_a=a, period_b=b, day_filter=day_filter, n_pairs=len(x),
               n_routes=x.route_id.nunique(), n_days=x.date.nunique())
    if len(x) < 2:
        return out, x.assign(diff=diff)
    lo, hi = day_block_bootstrap(diff.to_numpy(), x.date.to_numpy())
    lo_adj, hi_adj = day_block_bootstrap(diff.to_numpy(), x.date.to_numpy(), alpha=0.05 / len(CONTRASTS))
    per_route = diff.groupby(x.route_id).mean()
    out.update(mean_diff=diff.mean(), median_diff=diff.median(), sd_diff=diff.std(ddof=1),
               effect_size_dz=diff.mean() / diff.std(ddof=1),
               ci95_low=lo, ci95_high=hi, ci_bonferroni_low=lo_adj, ci_bonferroni_high=hi_adj,
               pct_pairs_a_higher=(diff > 0).mean() * 100,
               routes_a_higher=int((per_route > 0).sum()))
    return out, x.assign(diff=diff)


def identical_site_groups(overlap, route_ids):
    parent = {r: r for r in route_ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for r in overlap[overlap.site_jaccard >= 0.999].itertuples():
        if r.route_id_a in parent and r.route_id_b in parent:
            parent[find(r.route_id_a)] = find(r.route_id_b)
    groups = {}
    for r in route_ids:
        groups.setdefault(find(r), []).append(r)
    return [sorted(g) for g in groups.values() if len(g) > 1]


# ---------------------------------------------------------------- analyses
def coverage_table(d):
    base = d["daily"][(d["daily"].scenario == PRIMARY)
                      & d["daily"].route_id.isin(eligible_routes(d["rankings"], PRIMARY))]
    t = (base.groupby(["date", "period"])
         .agg(routes_with_score=("eligible_score", "count"), routes_expected=("route_id", "nunique"),
              mean_temporal_coverage=("temporal_coverage", "mean"))
         .reset_index())
    t["is_weekend"] = t.date.isin(WEEKEND)
    return t


def period_summary(d):
    rk = d["rankings"][(d["rankings"].scenario == PRIMARY) & d["rankings"].rank_eligible]
    pv = rk.pivot(index="route_id", columns="period", values="mean_daily_score")
    peak = pv[PERIODS].idxmax(axis=1)
    rows = []
    for p in PERIODS + ["all_day"]:
        v = pv[p].dropna()
        rows.append(dict(period=p, period_th=PERIOD_TH[p], n_routes=len(v), median_score=v.median(),
                         mean_score=v.mean(), q25=v.quantile(.25), q75=v.quantile(.75),
                         min_score=v.min(), max_score=v.max(),
                         routes_peaking_here=int((peak == p).sum()) if p != "all_day" else np.nan))
    return pd.DataFrame(rows), pv, peak


def time_profile_summary(d):
    rk_ok = eligible_routes(d["rankings"], PRIMARY)
    p = d["profiles"][(d["profiles"].scenario == PRIMARY) & d["profiles"].route_id.isin(rk_ok)]
    g = p.groupby("clock_time")["mean_score"]
    return pd.DataFrame({"n_routes": g.count(), "median_score": g.median(), "q25": g.quantile(.25),
                         "q75": g.quantile(.75)}).reset_index()


def paired_tables(d):
    rows, daily_rows, route_rows = [], [], []
    for sc in SCENARIOS:
        w = wide_daily(d["daily"], d["rankings"], sc)
        for a, b in CONTRASTS:
            for f in ["all", "weekday", "weekend"]:
                s, x = paired_contrast(w, a, b, f)
                rows.append(dict(scenario=sc, **s))
                if sc == PRIMARY and f == "all":
                    for date, g in x.groupby("date"):
                        daily_rows.append(dict(period_a=a, period_b=b, date=date, is_weekend=date in WEEKEND,
                                               n_routes=len(g), mean_diff=g["diff"].mean(),
                                               median_diff=g["diff"].median()))
                    for rid, g in x.groupby("route_id"):
                        route_rows.append(dict(period_a=a, period_b=b, route_id=rid, n_days=len(g),
                                               mean_diff=g["diff"].mean(), min_diff=g["diff"].min(),
                                               max_diff=g["diff"].max()))
    return pd.DataFrame(rows), pd.DataFrame(daily_rows), pd.DataFrame(route_rows)


def weekday_weekend(d):
    base = d["daily"][(d["daily"].scenario == PRIMARY)
                      & d["daily"].route_id.isin(eligible_routes(d["rankings"], PRIMARY))
                      & d["daily"].eligible_score.notna()]
    per_route = (base.groupby(["period", "route_id", "is_weekend"]).eligible_score.mean()
                 .unstack("is_weekend").dropna().rename(columns={False: "weekday_mean", True: "weekend_mean"})
                 .reset_index())
    per_route["weekend_minus_weekday"] = per_route.weekend_mean - per_route.weekday_mean
    s = (per_route.groupby("period")
         .agg(n_routes=("route_id", "count"), weekday_mean=("weekday_mean", "mean"),
              weekend_mean=("weekend_mean", "mean"), mean_diff=("weekend_minus_weekday", "mean"),
              median_diff=("weekend_minus_weekday", "median"),
              routes_weekend_higher=("weekend_minus_weekday", lambda v: int((v > 0).sum())))
         .reindex(PERIODS + ["all_day"]).reset_index())
    s.insert(1, "period_th", s.period.map(PERIOD_TH))
    s["n_weekday_days"], s["n_weekend_days"] = 5, 2
    return s, per_route


def rank_robustness(d):
    s = d["sens"][d["sens"].comparison_eligible]
    rows = []
    for alt in ALTERNATIVES:
        g = s[s.alternative_scenario == alt]
        k = min(TOP_K, len(g))
        top_b = set(g[g.baseline_rank_common <= k].route_id)
        top_a = set(g[g.alternative_rank_common <= k].route_id)
        rows.append(dict(alternative_scenario=alt, routes_compared=len(g),
                         spearman_rank_corr=g.baseline_rank_common.corr(g.alternative_rank_common, method="spearman"),
                         median_abs_rank_shift=g.rank_shift.abs().median(),
                         max_abs_rank_shift=g.rank_shift.abs().max(),
                         routes_shift_over_5=int((g.rank_shift.abs() > RANK_SHIFT_FLAG).sum()),
                         top10_retained=len(top_b & top_a), top10_size=k))
    return pd.DataFrame(rows)


def route_summary(d, pv, peak, ww_route, paired_route, groups):
    f = d["final"].set_index("route_id")
    out = f[["route_label", "ranking_status", "rank", "mean_daily_score", "std_daily_score",
             "eligible_days", "n_sites_expected", "n_pairs_used", "n_unresolved_pairs",
             "mapping_sensitivity_status"]].rename(columns={"rank": "rank_all_day",
                                                            "mean_daily_score": "score_all_day",
                                                            "std_daily_score": "sd_between_days"})
    out["cv_pct"] = out.sd_between_days / out.score_all_day * 100
    for p in PERIODS:
        out[f"score_{p}"] = pv[p]
    out["peak_period"] = peak
    out["period_range"] = pv[PERIODS].max(axis=1) - pv[PERIODS].min(axis=1)
    ed = paired_route[(paired_route.period_a == "evening_16_19") & (paired_route.period_b == "daytime_09_16")]
    out["evening_minus_daytime"] = ed.set_index("route_id").mean_diff
    out["evening_minus_daytime_days"] = ed.set_index("route_id").n_days
    wa = ww_route[ww_route.period == "all_day"].set_index("route_id")
    out["weekday_score"], out["weekend_score"] = wa.weekday_mean, wa.weekend_mean
    s = d["sens"][d["sens"].comparison_eligible]
    for alt in ALTERNATIVES:
        out[f"rank_shift_{alt}"] = s[s.alternative_scenario == alt].set_index("route_id").rank_shift
    top = s[s.alternative_rank_common <= TOP_K].groupby("route_id").alternative_scenario.nunique()
    out["top10_in_n_alternatives"] = top.reindex(out.index).fillna(0).astype(int)
    out.loc[out.rank_all_day.isna(), "top10_in_n_alternatives"] = np.nan
    gid = {r: "+".join(g) for g in groups for r in g}
    out["identical_site_group"] = pd.Series(gid)
    out = out.join(d["meta"])
    return out.reset_index().sort_values(["rank_all_day", "route_id"], na_position="last")


def expressway_table(rs):
    r = rs[rs.rank_all_day.notna()]
    return (r.groupby("uses_expressway").score_all_day
            .agg(n_routes="count", mean_score="mean", median_score="median", min_score="min", max_score="max")
            .reset_index())


# ---------------------------------------------------------------- figures
def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    thai = [f for f in ["Thonburi", "Leelawadee UI", "Leelawadee", "Tahoma", "Noto Sans Thai",
                        "Sarabun", "Garuda", "Loma"] if f in have]
    plt.rcParams.update({"font.family": thai + ["DejaVu Sans"], "figure.dpi": 110, "savefig.dpi": 160,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.alpha": .25, "axes.titleweight": "bold", "axes.titlesize": 12})
    return plt


INK, ACC, HOT, COOL, WK, MUTE = "#16201d", "#0d6b5b", "#b5431f", "#2f6db3", "#6a55c9", "#8a9691"


def make_figures(res):
    plt = setup_matplotlib()
    FIG.mkdir(parents=True, exist_ok=True)
    files = []

    # 1 daily profile
    tp = res["time_profile"]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(tp))
    for a, b in [("06:00", "09:00"), ("16:00", "19:00")]:
        ia, ib = tp.index[tp.clock_time == a][0], tp.index[tp.clock_time == b][0]
        ax.axvspan(ia, ib, color=ACC, alpha=.07)
    ax.fill_between(x, tp.q25, tp.q75, color=MUTE, alpha=.3, label="IQR ระหว่างสาย")
    ax.plot(x, tp.median_score, color=INK, lw=2.2, label="มัธยฐาน")
    ticks = [i for i, t in enumerate(tp.clock_time) if t.endswith(":00")]
    ax.set_xticks(ticks, [tp.clock_time[i] for i in ticks], rotation=0, fontsize=8)
    ax.set_ylabel("คะแนนความหนาแน่นสัมพัทธ์")
    ax.set_title(f"รูปแบบตามเวลาของวัน · {int(tp.n_routes.max())} สายที่จัดอันดับได้ · ผลหลัก")
    ax.legend(loc="upper left", frameon=False)
    files.append(save(fig, "fig1_daily_profile.png"))

    # 2 period distribution + peak counts
    pv, ps = res["period_wide"], res["period_summary"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [2.2, 1]})
    data = [pv[p].dropna() for p in PERIODS]
    a1.boxplot(data, widths=.5, showfliers=False, medianprops={"color": HOT, "lw": 2})
    rng = np.random.default_rng(1)
    for i, v in enumerate(data, 1):
        a1.scatter(i + rng.uniform(-.15, .15, len(v)), v, s=10, color=ACC, alpha=.5, zorder=3)
    a1.set_xticks(range(1, 5), [PERIOD_TH[p] for p in PERIODS])
    a1.set_ylabel("คะแนนเฉลี่ยรายวันของสาย")
    a1.set_title("คะแนนแต่ละช่วงเวลา (จุด = สาย)")
    pk = ps[ps.period.isin(PERIODS)]
    a2.barh([PERIOD_TH[p] for p in pk.period][::-1], pk.routes_peaking_here[::-1], color=[ACC] * 4)
    for i, v in enumerate(pk.routes_peaking_here[::-1]):
        a2.text(v + .5, i, str(int(v)), va="center")
    a2.set_title("จำนวนสายที่พีคในช่วงนั้น")
    a2.grid(False)
    files.append(save(fig, "fig2_period_comparison.png"))

    # 3 evening - daytime by day
    pdly, pr = res["paired_daily"], res["paired_route_days"]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    dates = sorted(pr.date.unique())
    for i, dt in enumerate(dates):
        v = pr[pr.date == dt]["diff"]
        c = WK if dt in WEEKEND else ACC
        ax.scatter(i + rng.uniform(-.2, .2, len(v)), v, s=11, color=c, alpha=.45)
        m = v.mean()
        ax.plot([i - .3, i + .3], [m, m], color=INK, lw=3)
        ax.text(i + .33, m, f"{m:+.1f}", va="center", fontsize=9, color=INK)
    ax.axhline(0, color=INK, lw=1, alpha=.5)
    labs = [pd.Timestamp(t).strftime("%d %a") for t in dates]
    ax.set_xticks(range(len(dates)), labs)
    ax.set_ylabel("เย็น − กลางวัน (คะแนน)")
    main = res["paired"].query("scenario==@PRIMARY and period_a=='evening_16_19' and period_b=='daytime_09_16' and day_filter=='all'").iloc[0]
    ax.set_title(f"เย็น − กลางวัน ในสายและวันเดียวกัน · เฉลี่ย {main.mean_diff:+.1f} "
                 f"[95% CI {main.ci95_low:+.1f}, {main.ci95_high:+.1f}] · n={int(main.n_pairs)} คู่")
    files.append(save(fig, "fig3_evening_minus_daytime_by_day.png"))

    # 4 weekday vs weekend dumbbell
    ww = res["weekday_weekend"]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for i, r in enumerate(ww.itertuples()):
        ax.plot([r.weekend_mean, r.weekday_mean], [i, i], color=MUTE, lw=3, zorder=1)
        ax.scatter(r.weekday_mean, i, color=ACC, s=60, zorder=2, label="วันธรรมดา (5 วัน)" if i == 0 else None)
        ax.scatter(r.weekend_mean, i, color=WK, s=60, zorder=2, label="เสาร์–อาทิตย์ (2 วัน)" if i == 0 else None)
        ax.text(max(r.weekday_mean, r.weekend_mean) + .8, i, f"{r.mean_diff:+.1f}", va="center", fontsize=9)
    ax.set_yticks(range(len(ww)), ww.period_th)
    ax.invert_yaxis()
    ax.set_xlabel("คะแนนเฉลี่ยข้ามสาย")
    ax.set_title("วันธรรมดา vs เสาร์–อาทิตย์ (เชิงพรรณนา)")
    ax.legend(frameon=False, loc="lower left", fontsize=9)
    files.append(save(fig, "fig4_weekday_vs_weekend.png"))

    # 5 robustness of the evening-daytime effect across scenarios (forest)
    fr = res["paired"].query("period_a=='evening_16_19' and period_b=='daytime_09_16' and day_filter=='all'")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for i, r in enumerate(fr.itertuples()):
        c = ACC if r.scenario == PRIMARY else (HOT if r.scenario == "all_pairs_count95" else INK)
        ax.plot([r.ci95_low, r.ci95_high], [i, i], color=c, lw=2.5)
        ax.scatter(r.mean_diff, i, color=c, s=50, zorder=3)
        ax.text(r.ci95_high + .3, i, f"{r.mean_diff:+.1f}", va="center", fontsize=9)
    ax.axvline(0, color=INK, lw=1, alpha=.5)
    ax.set_yticks(range(len(fr)), fr.scenario)
    ax.invert_yaxis()
    ax.set_xlabel("เย็น − กลางวัน (คะแนน) · 95% CI day-block bootstrap")
    ax.set_title("ผลเย็น > กลางวัน คงอยู่ไหมเมื่อเปลี่ยนสมมติฐาน")
    files.append(save(fig, "fig5_evening_effect_robustness.png"))

    # 6 top routes: rank in each scenario
    rs = res["route_summary"]
    top = rs[rs.rank_all_day.notna()].head(15)
    s = res["sens_ok"]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    marks = {"screened_occ95": "s", "all_pairs_imputed_occ95": "^", "all_pairs_occ90": "v",
             "all_pairs_occ99": "D", "all_pairs_count95": "X"}
    for i, r in enumerate(top.itertuples()):
        ax.scatter(r.rank_all_day, i, color=ACC, s=70, zorder=3)
        for alt, mk in marks.items():
            m = s[(s.alternative_scenario == alt) & (s.route_id == r.route_id)]
            if len(m):
                ax.scatter(m.alternative_rank_common.iloc[0], i, marker=mk, s=34,
                           color=HOT if alt == "all_pairs_count95" else MUTE, zorder=2)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], ls="", marker="o", ms=9, color=ACC, label="ผลหลัก all_pairs_occ95")]
    handles += [Line2D([], [], ls="", marker=mk, ms=6, color=HOT if alt == "all_pairs_count95" else MUTE,
                       label=alt) for alt, mk in marks.items()]
    ax.axvline(TOP_K + .5, color=INK, lw=1, ls="--", alpha=.5)
    ax.set_yticks(range(len(top)), [f"{r.route_label}" for r in top.itertuples()])
    ax.invert_yaxis()
    ax.set_xlabel("อันดับ (1 = หนาแน่นสัมพัทธ์สูงสุด) · เส้นประ = ขอบ Top 10 · ไม่มีจุด = ไม่มีผลเทียบที่ผ่านเกณฑ์")
    ax.set_title("15 สายอันดับต้น: อันดับในแต่ละ scenario (จุดทับกัน = อันดับเท่ากัน)")
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="lower right")
    files.append(save(fig, "fig6_top_routes_rank_robustness.png"))
    return files


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    return FIG / name


# ---------------------------------------------------------------- main
def run(figures=True):
    d = load()
    OUT.mkdir(parents=True, exist_ok=True)
    groups = identical_site_groups(d["overlap"], list(d["final"].route_id))
    ps, pv, peak = period_summary(d)
    paired, paired_daily, paired_route = paired_tables(d)
    ww, ww_route = weekday_weekend(d)
    rs = route_summary(d, pv, peak, ww_route, paired_route, groups)
    w = wide_daily(d["daily"], d["rankings"], PRIMARY)
    _, ed_days = paired_contrast(w, "evening_16_19", "daytime_09_16")
    sens_ok = d["sens"][d["sens"].comparison_eligible]
    lab = d["final"].set_index("route_id").route_label
    grp = pd.DataFrame([dict(group_id=i + 1, route_ids="+".join(g), route_labels=" | ".join(lab[r] for r in g),
                             n_routes=len(g), score_all_day=rs.set_index("route_id").score_all_day.get(g[0]),
                             rank_all_day=rs.set_index("route_id").rank_all_day.get(g[0]))
                        for i, g in enumerate(groups)])
    res = dict(
        coverage=coverage_table(d), period_summary=ps, period_wide=pv, time_profile=time_profile_summary(d),
        paired=paired, paired_daily=paired_daily, paired_route=paired_route, paired_route_days=ed_days,
        weekday_weekend=ww, weekday_weekend_route=ww_route, rank_robustness=rank_robustness(d),
        route_summary=rs, identical_groups=grp, expressway=expressway_table(rs), sens_ok=sens_ok)
    res["paired_route"] = res["paired_route"].merge(lab.rename("route_label"), left_on="route_id",
                                                    right_index=True, how="left")
    res["sample_sizes"] = sample_sizes(res, d)
    write_csvs(res)
    if figures:
        res["figures"] = make_figures(res)
    return res


def sample_sizes(res, d):
    p = res["paired"].query("scenario==@PRIMARY and day_filter=='all'")
    rows = [dict(analysis="routes in catalogue", n_routes=len(d["final"]), n_days=7, n_units=len(d["final"]), unit="route"),
            dict(analysis="ranked routes (primary, all_day)", n_routes=int(d["final"]["rank"].notna().sum()), n_days=7,
                 n_units=int(d["final"]["rank"].notna().sum()), unit="route")]
    for r in p.itertuples():
        rows.append(dict(analysis=f"paired {r.period_a} - {r.period_b}", n_routes=r.n_routes, n_days=r.n_days,
                         n_units=r.n_pairs, unit="route-day pair"))
    ww = res["weekday_weekend"]
    for r in ww.itertuples():
        rows.append(dict(analysis=f"weekday vs weekend {r.period}", n_routes=r.n_routes, n_days=7,
                         n_units=r.n_routes, unit="route (5 weekday + 2 weekend days)"))
    for r in res["rank_robustness"].itertuples():
        rows.append(dict(analysis=f"rank robustness vs {r.alternative_scenario}", n_routes=r.routes_compared,
                         n_days=7, n_units=r.routes_compared, unit="route"))
    return pd.DataFrame(rows)


CSV_FILES = {
    "sample_sizes.csv": "sample_sizes", "coverage_by_date_period.csv": "coverage",
    "route_summary.csv": "route_summary", "period_summary.csv": "period_summary",
    "time_profile_summary.csv": "time_profile", "paired_period_differences.csv": "paired",
    "paired_daily_means.csv": "paired_daily", "route_paired_differences.csv": "paired_route",
    "weekday_weekend_summary.csv": "weekday_weekend", "weekday_weekend_by_route.csv": "weekday_weekend_route",
    "rank_robustness.csv": "rank_robustness", "identical_site_groups.csv": "identical_groups",
    "expressway_comparison.csv": "expressway",
}


def write_csvs(res):
    for fn, key in CSV_FILES.items():
        res[key].round(4).to_csv(OUT / fn, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    r = run()
    print(f"wrote {len(CSV_FILES)} CSVs to {OUT.relative_to(ROOT)} and {len(r['figures'])} figures to {FIG.relative_to(ROOT)}")
