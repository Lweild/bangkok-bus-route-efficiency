"""Figures for the person-4 handoff. Requires matplotlib, pandas, numpy."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from route_congestion_model import PRIMARY_SCENARIO

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'data/processed/modeling'
FIG = ROOT/'analysis/modeling_figures'


def run():
    FIG.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':120})
    ranks = pd.read_csv(OUT/'route_rankings.csv',dtype={'route_id':str})
    base = ranks.loc[(ranks.scenario==PRIMARY_SCENARIO) & (ranks.period=='all_day') & ranks.rank_eligible].sort_values('rank')
    fig,ax=plt.subplots(figsize=(9,6))
    top=base.head(15).iloc[::-1]
    ax.barh(top.route_id,top.mean_daily_score,color='#2166ac')
    ax.set(xlim=(0,100),xlabel='Relative occupancy score (0–100)',ylabel='Route ID',title='Highest mean scores at monitored sites\nAll eligible spatial pairs, observed frames, 25–31 Aug 2026')
    for i,row in enumerate(top.itertuples()):ax.text(row.mean_daily_score+.7,i,f'{row.mean_daily_score:.1f} | {row.n_sites_expected} sites',va='center',fontsize=8)
    fig.tight_layout();fig.savefig(FIG/'route_ranking.png');plt.close(fig)

    profile=pd.read_csv(OUT/'route_time_profiles.csv',dtype={'route_id':str})
    fig,ax=plt.subplots(figsize=(10,5))
    for rid in base.head(5).route_id:
        p=profile.loc[(profile.scenario==PRIMARY_SCENARIO)&(profile.route_id==rid)].sort_values('clock_time')
        ax.plot(np.arange(len(p)),p.mean_score,label=rid,lw=1.5)
    ax.set(ylim=(0,100),xlabel='Time (Asia/Bangkok)',ylabel='Relative occupancy score',title='Mean daily profiles of the top five routes')
    ticks=np.arange(0,90,12);ax.set_xticks(ticks,[f'{6+t//6:02d}:00' for t in ticks]);ax.legend(title='Route',ncol=5)
    fig.tight_layout();fig.savefig(FIG/'daily_profiles.png');plt.close(fig)

    cam=pd.read_csv(OUT/'camera_scores.csv.gz',parse_dates=['time_bin'])
    coverage=cam.groupby([cam.time_bin.dt.strftime('%Y-%m-%d'),cam.time_bin.dt.strftime('%H:%M')])['observed'].mean().unstack()
    fig,ax=plt.subplots(figsize=(11,3.4));im=ax.imshow(coverage,aspect='auto',cmap='YlGnBu',vmin=0,vmax=1)
    ax.set_yticks(range(len(coverage)),coverage.index);ax.set_xticks(ticks,[coverage.columns[t] for t in ticks]);ax.set(xlabel='Time (Asia/Bangkok)',title='Fraction of cameras with observed usable frames')
    fig.colorbar(im,ax=ax,label='Observed fraction');fig.tight_layout();fig.savefig(FIG/'observed_coverage.png');plt.close(fig)

    sensitivity=pd.read_csv(OUT/'score_sensitivity.csv')
    s=sensitivity.loc[(sensitivity.alternative_scenario=='screened_occ95')&sensitivity.comparison_eligible]
    fig,ax=plt.subplots(figsize=(6,6));ax.scatter(s.baseline_rank_common,s.alternative_rank_common,color='#b35806',alpha=.7)
    maximum=max(s.baseline_rank_common.max(),s.alternative_rank_common.max())
    ax.plot([1,maximum],[1,maximum],color='gray',ls='--')
    ax.set(xlabel='Rank: all eligible spatial pairs (primary)',ylabel='Rank: screened mapping (sensitivity)',title='Mapping sensitivity on common valid bins\nSame route set in both ranks')
    fig.tight_layout();fig.savefig(FIG/'mapping_sensitivity.png');plt.close(fig)
    print('Saved four figures to',FIG)


if __name__=='__main__':run()
