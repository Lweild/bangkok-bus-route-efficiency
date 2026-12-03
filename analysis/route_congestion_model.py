"""Reproducible descriptive congestion index; local files only.

Run: python analysis/route_congestion_model.py
Dependencies: numpy, pandas. No speed/travel-time prediction is claimed.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/processed/modeling'
PRIMARY_SCENARIO = 'all_pairs_occ95'
CONFIG = dict(site_radius_m=100, min_calibration_frames=100,
              min_calibration_days=3, min_valid_sites=2, min_site_fraction=2/3,
              min_rank_sites=3, min_daily_fraction=0.7, min_week_days=5,
              timezone='Asia/Bangkok', score_unit='relative_observed_occupancy_0_100')


def save(frame, name):
    frame.to_csv(OUT / name, index=False, encoding='utf-8-sig', float_format='%.6f')


def scale_score(values, reference):
    return (100 * values / reference.where(reference > 0)).clip(0, 100)


def assign_sites(cameras):
    # Deterministic complete-link groups: every pair in a site is <=100 m.
    # These group camera locations, not field-of-view polygons.
    lat = np.radians(cameras.latitude.to_numpy())
    lon = np.radians(cameras.longitude.to_numpy())
    a = np.sin((lat[:, None]-lat[None, :])/2)**2 + np.cos(lat[:, None])*np.cos(lat[None, :])*np.sin((lon[:, None]-lon[None, :])/2)**2
    dist = 6371008.8 * 2*np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    clusters = []
    assigned = []
    for i in range(len(cameras)):
        found = next((j for j, members in enumerate(clusters)
                      if all(dist[i, m] <= CONFIG['site_radius_m'] for m in members)), None)
        if found is None:
            found = len(clusters)
            clusters.append([])
        clusters[found].append(i)
        assigned.append(f'S{found+1:03d}')
    return cameras.assign(site_id=assigned)


def read_inputs():
    cleaned = pd.read_csv(ROOT/'data/processed/cleaned_dataset.csv', dtype={'camera_id':str})
    cleaned['time_bin'] = pd.to_datetime(cleaned.time_bin)
    if cleaned.duplicated(['camera_id','time_bin']).any():
        raise ValueError('Duplicate camera/time_bin input')
    for col in ['is_readable','is_imputed','is_missing']:
        cleaned[col] = cleaned[col].astype(str).str.lower().eq('true')
    cleaned['date'] = cleaned.time_bin.dt.strftime('%Y-%m-%d')
    cleaned['valid_range'] = cleaned.occupancy_ratio.between(0,1) & cleaned.n_total.ge(0)
    cleaned['observed'] = cleaned.valid_range & cleaned.is_readable & ~cleaned.is_missing & ~cleaned.is_imputed
    cleaned['usable_with_imputation'] = cleaned.observed | (cleaned.valid_range & cleaned.is_imputed)
    route_lines = pd.read_csv(ROOT/'data/processed/bus_routes.csv', dtype={'route_id':str})
    routes = route_lines.drop_duplicates('route_id')[['route_id','route_label']]
    mapping = pd.read_csv(ROOT/'data/processed/camera_route_mapping.csv',dtype={'camera_id':str,'route_id':str})
    if mapping.duplicated(['camera_id','route_id']).any():
        raise ValueError('Duplicate camera/route mapping')
    review = pd.read_csv(ROOT/'analysis/camera_route_ai_review.csv',dtype={'camera_id':str,'route_id':str})
    mapping = mapping.merge(review[['camera_id','route_id','ai_assessment']],on=['camera_id','route_id'],how='left',validate='one_to_one')
    manual = pd.read_csv(ROOT/'analysis/camera_route_manual_check.csv',dtype={'camera_id':str,'route_id':str})
    mapping = mapping.merge(manual[['camera_id','route_id','match_status']],on=['camera_id','route_id'],how='left',validate='one_to_one')
    mapping['match_status'] = mapping.match_status.fillna('pending')
    if not mapping.match_status.isin(['pending','confirmed','rejected','uncertain']).all():
        raise ValueError('Unknown manual match_status')
    valid_lines = route_lines.loc[route_lines.geometry_verified.astype(str).str.lower().eq('true') & route_lines.is_main_direction.astype(str).str.lower().eq('true')]
    line_keys = set(zip(valid_lines.route_id,valid_lines.direction))
    mapping['source_eligible'] = [key in line_keys for key in zip(mapping.route_id,mapping.nearest_direction)]
    mapping['source_eligible'] &= mapping.distance_m.between(0,50)
    # Primary policy: retain spatial candidates unless there is exclusion evidence.
    # Expressway flags and elevation ambiguity alone cannot prove a mismatch.
    mapping['included_all'] = mapping.source_eligible & ~mapping.match_status.eq('rejected')
    mapping['screened'] = mapping.included_all & (mapping.match_status.eq('confirmed') | (mapping.ai_assessment.eq('likely_match') & ~mapping.match_status.eq('uncertain')))
    mapping['unresolved_flag'] = mapping.included_all & ~mapping.screened
    mapping['usage_decision'] = np.select(
        [mapping.match_status.eq('rejected'),~mapping.source_eligible,mapping.unresolved_flag],
        ['exclude_rejected','exclude_source_invalid','include_with_uncertainty'],default='include_spatial_candidate')
    mapping['decision_reason'] = np.select(
        [mapping.match_status.eq('rejected'),~mapping.source_eligible,mapping.unresolved_flag],
        ['Explicit rejection overrides AI','Source line or 50m criterion failed',
         'Within source spatial criterion; no demonstrated mismatch; retain uncertainty and compare exclusion'],
        default='Within source spatial criterion; no additional AI warning; not ground truth')
    cameras = cleaned[['camera_id','latitude','longitude']].drop_duplicates('camera_id').copy()
    cameras = cameras.sort_values('camera_id', key=lambda s:s.astype(int)).reset_index(drop=True)
    cameras = assign_sites(cameras)
    mapping = mapping.merge(cameras,on='camera_id',validate='many_to_one')
    return cleaned, routes, mapping


def calibrate(data):
    observed = data.loc[data.observed]
    group = observed.groupby('camera_id')
    cal = group.agg(n_observed=('occupancy_ratio','count'), n_days=('date','nunique'))
    for q in [90,95,99]:
        cal[f'occ_q{q}'] = group.occupancy_ratio.quantile(q/100)
    cal['count_q95'] = group.n_total.quantile(.95)
    cal['calibration_eligible'] = (cal.n_observed >= CONFIG['min_calibration_frames']) & (cal.n_days >= CONFIG['min_calibration_days']) & cal.occ_q95.gt(0)
    return cal.reset_index()


def score_scenario(data, routes, mapping, name, policy='screened', imputed=False, feature='occupancy_ratio', reference='occ_q95'):
    selected = mapping.loc[mapping[policy]].copy()
    coverage = selected.groupby('route_id').agg(n_mapped_cameras=('camera_id','nunique'), n_sites_expected=('site_id','nunique'))
    available = data.loc[data.usable_with_imputation if imputed else data.observed].copy()
    available = available.loc[available.calibration_eligible.fillna(False)]
    available['camera_score'] = scale_score(available[feature], available[reference])
    available = available.loc[available.camera_score.notna()]
    joined = selected[['route_id','camera_id','site_id']].merge(available[['camera_id','time_bin','camera_score','is_imputed']],on='camera_id',validate='many_to_many')
    site = joined.groupby(['route_id','site_id','time_bin']).agg(site_score=('camera_score','mean'), n_cameras=('camera_id','nunique'), n_imputed=('is_imputed','sum')).reset_index()
    scores = site.groupby(['route_id','time_bin']).agg(score_raw=('site_score','mean'), n_sites_valid=('site_id','nunique'), n_cameras_valid=('n_cameras','sum'), n_imputed_cameras=('n_imputed','sum'))
    grid = pd.MultiIndex.from_product([routes.route_id, sorted(data.time_bin.unique())],names=['route_id','time_bin'])
    scores = scores.reindex(grid).reset_index().merge(coverage,on='route_id',how='left',validate='many_to_one')
    counts = ['n_sites_valid','n_cameras_valid','n_imputed_cameras','n_sites_expected','n_mapped_cameras']
    scores[counts] = scores[counts].fillna(0).astype(int)
    scores['site_fraction'] = scores.n_sites_valid / scores.n_sites_expected.replace(0,np.nan)
    scores['imputed_fraction'] = scores.n_imputed_cameras / scores.n_cameras_valid.replace(0,np.nan)
    usable = (scores.n_sites_valid >= CONFIG['min_valid_sites']) & (scores.site_fraction >= CONFIG['min_site_fraction'])
    scores['score'] = scores.score_raw.where(usable)
    scores['rank_eligible'] = usable & scores.n_sites_expected.ge(CONFIG['min_rank_sites'])
    scores['scenario'] = name
    scores['date'] = scores.time_bin.dt.strftime('%Y-%m-%d')
    h = scores.time_bin.dt.hour
    scores['period'] = np.select([h<9,h<16,h<19],['morning_06_09','daytime_09_16','evening_16_19'],default='late_19_21')
    scores['rank'] = scores.score.where(scores.rank_eligible).groupby(scores.time_bin).rank(ascending=False,method='min')
    return scores


def summarize(times):
    all_day = times.assign(period='all_day')
    expanded = pd.concat([times,all_day],ignore_index=True)
    daily = expanded.groupby(['scenario','route_id','date','period']).agg(
        mean_score=('score','mean'), n_valid_bins=('score','count'), n_expected_bins=('time_bin','count'),
        n_sites_expected=('n_sites_expected','first'), mean_site_fraction=('site_fraction','mean'),
        mean_imputed_fraction=('imputed_fraction','mean')).reset_index()
    daily['temporal_coverage'] = daily.n_valid_bins/daily.n_expected_bins
    daily['rank_eligible'] = daily.temporal_coverage.ge(CONFIG['min_daily_fraction']) & daily.n_sites_expected.ge(CONFIG['min_rank_sites'])
    daily['rank'] = daily.mean_score.where(daily.rank_eligible).groupby([daily.scenario,daily.date,daily.period]).rank(ascending=False,method='min')
    daily['eligible_score'] = daily.mean_score.where(daily.rank_eligible)
    weekly = daily.groupby(['scenario','route_id','period']).agg(
        mean_daily_score=('eligible_score','mean'), std_daily_score=('eligible_score','std'),
        eligible_days=('eligible_score','count'), expected_days=('date','count'),
        n_sites_expected=('n_sites_expected','first'), mean_temporal_coverage=('temporal_coverage','mean')).reset_index()
    weekly['rank_eligible'] = weekly.eligible_days.ge(CONFIG['min_week_days']) & weekly.n_sites_expected.ge(CONFIG['min_rank_sites'])
    weekly['rank'] = weekly.mean_daily_score.where(weekly.rank_eligible).groupby([weekly.scenario,weekly.period]).rank(ascending=False,method='min')
    return daily, weekly


def sensitivities(times):
    # Compare scenarios on exactly the same valid time bins for each route.
    base = times.loc[(times.scenario==PRIMARY_SCENARIO) & times.rank_eligible,['route_id','time_bin','score']]
    rows = []
    for name in times.scenario.unique():
        if name == PRIMARY_SCENARIO: continue
        other = times.loc[(times.scenario==name)&times.rank_eligible,['route_id','time_bin','score']]
        paired = base.merge(other,on=['route_id','time_bin'],suffixes=('_baseline','_alternative'),validate='one_to_one')
        g = paired.groupby('route_id').agg(common_bins=('time_bin','count'), baseline_mean=('score_baseline','mean'), alternative_mean=('score_alternative','mean')).reset_index()
        g['paired_delta'] = g.alternative_mean-g.baseline_mean
        g['comparison_eligible'] = g.common_bins.ge(len(times.time_bin.unique())*.7)
        g['baseline_rank_common'] = g.baseline_mean.where(g.comparison_eligible).rank(ascending=False,method='min')
        g['alternative_rank_common'] = g.alternative_mean.where(g.comparison_eligible).rank(ascending=False,method='min')
        g['rank_shift'] = g.alternative_rank_common-g.baseline_rank_common
        g['alternative_scenario'] = name
        rows.append(g)
    return pd.concat(rows,ignore_index=True)


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    data, routes, mapping = read_inputs()
    cal = calibrate(data)
    data = data.merge(cal,on='camera_id',how='left',validate='many_to_one')
    save(cal,'camera_calibration.csv')
    save(mapping,'mapping_used.csv')
    save(mapping[['camera_id','route_id','nearest_direction','distance_m','ai_assessment','match_status','source_eligible','included_all','screened','unresolved_flag','usage_decision','decision_reason']],'mapping_decisions.csv')
    scenarios = [
        ('all_pairs_occ95',dict(policy='included_all')),
        ('screened_occ95',{}),
        ('all_pairs_imputed_occ95',dict(policy='included_all',imputed=True)),
        ('all_pairs_occ90',dict(policy='included_all',reference='occ_q90')),
        ('all_pairs_occ99',dict(policy='included_all',reference='occ_q99')),
        ('all_pairs_count95',dict(policy='included_all',feature='n_total',reference='count_q95')),
    ]
    times = pd.concat([score_scenario(data,routes,mapping,name,**kwargs) for name,kwargs in scenarios],ignore_index=True)
    daily, weekly = summarize(times)
    sensitivity = sensitivities(times)
    # Export every route, including unavailable scores; blank is not zero.
    times = times.merge(routes,on='route_id',validate='many_to_one')
    daily = daily.merge(routes,on='route_id',validate='many_to_one')
    weekly = weekly.merge(routes,on='route_id',validate='many_to_one')
    save(times,'route_time_scores.csv.gz')
    save(daily,'route_daily_scores.csv')
    save(weekly,'route_rankings.csv')
    save(sensitivity,'score_sensitivity.csv')
    coverage = weekly.loc[weekly.period.eq('all_day')].copy()
    coverage['ranking_status'] = np.select(
        [coverage.n_sites_expected.eq(0),coverage.n_sites_expected.lt(CONFIG['min_rank_sites']),~coverage.rank_eligible],
        ['no_selected_camera','fewer_than_3_sites','insufficient_valid_days'], default='eligible_preliminary')
    save(coverage,'route_coverage.csv')
    exposure = mapping.loc[mapping.included_all].groupby('route_id').agg(
        n_pairs_used=('camera_id','count'),n_unresolved_pairs=('unresolved_flag','sum'))
    final = coverage.loc[coverage.scenario.eq(PRIMARY_SCENARIO)].merge(exposure,on='route_id',how='left',validate='one_to_one')
    final[['n_pairs_used','n_unresolved_pairs']] = final[['n_pairs_used','n_unresolved_pairs']].fillna(0).astype(int)
    final['unresolved_pair_fraction'] = final.n_unresolved_pairs/final.n_pairs_used.replace(0,np.nan)
    comparison = sensitivity.loc[sensitivity.alternative_scenario.eq('screened_occ95'),['route_id','common_bins','comparison_eligible','paired_delta','baseline_rank_common','alternative_rank_common','rank_shift']]
    final = final.merge(comparison,on='route_id',how='left',validate='one_to_one')
    final['mapping_sensitivity_status'] = np.select(
        [~final.rank_eligible,~final.comparison_eligible.fillna(False).astype(bool),final.rank_shift.abs().gt(5)],
        ['not_ranked','no_qualified_screened_comparison','rank_changes_over_5'],default='rank_change_within_5')
    save(final,'route_scores_final.csv')
    site_sets = mapping.loc[mapping.included_all].groupby('route_id').site_id.agg(set).to_dict()
    overlap = []
    ids = sorted(site_sets)
    for i, left in enumerate(ids):
        for right in ids[i+1:]:
            common = site_sets[left] & site_sets[right]
            if common:
                overlap.append(dict(route_id_a=left,route_id_b=right,shared_sites=len(common),
                                    site_jaccard=len(common)/len(site_sets[left]|site_sets[right])))
    save(pd.DataFrame(overlap,columns=['route_id_a','route_id_b','shared_sites','site_jaccard']),'route_site_overlap.csv')
    profiles = times.groupby(['scenario','route_id',times.time_bin.dt.strftime('%H:%M').rename('clock_time')]).agg(mean_score=('score','mean'), valid_days=('score','count')).reset_index()
    save(profiles,'route_time_profiles.csv')
    camera_output = data[['camera_id','time_bin','date','occupancy_ratio','n_total','observed','is_imputed','occ_q95','calibration_eligible']].copy()
    camera_output['camera_score'] = scale_score(camera_output.occupancy_ratio,camera_output.occ_q95).where(camera_output.observed & camera_output.calibration_eligible.fillna(False))
    save(camera_output,'camera_scores.csv.gz')
    sources = ['data/processed/cleaned_dataset.csv','data/processed/camera_route_mapping.csv','data/processed/bus_routes.csv','analysis/camera_route_ai_review.csv','analysis/camera_route_manual_check.csv']
    metadata = {'primary_scenario':PRIMARY_SCENARIO,'mapping_policy':'retain spatial candidates without exclusion evidence; flag unresolved pairs',
                'config':CONFIG,'sources':{s:hashlib.sha256((ROOT/s).read_bytes()).hexdigest() for s in sources},
                'input_rows':len(data),'observed_rows':int(data.observed.sum()),'imputed_rows':int(data.is_imputed.sum()),
                'screened_pairs':int(mapping.screened.sum()),'all_pairs':int(mapping.included_all.sum()),
                'calibrated_cameras':int(cal.calibration_eligible.sum()),'rankable_routes_by_scenario':weekly.loc[weekly.period.eq('all_day') & weekly.rank_eligible].groupby('scenario').size().to_dict(),
                'time_min':str(data.time_bin.min()),'time_max':str(data.time_bin.max()),
                'score_interpretation':'Relative visual occupancy at monitored sites; not travel time, speed, or road capacity',
                'calibration_scope':'Same observation week, descriptive only; not out-of-sample prediction',
                'route_direction':'pooled, camera field-of-view directions are not known'}
    (OUT/'model_metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(metadata,ensure_ascii=False,indent=2))
    print(weekly.loc[(weekly.scenario==PRIMARY_SCENARIO) & (weekly.period=='all_day') & weekly.rank_eligible].sort_values('rank').head(10)[['route_id','mean_daily_score','rank','n_sites_expected']].to_string(index=False))
    return metadata


if __name__ == '__main__':
    run()
