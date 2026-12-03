"""Audit all requested pairs against local source geometry; no external requests.

This produces evidence for review, not a claim of human verification.
"""
import csv
import json
from collections import Counter
from pathlib import Path

from pyproj import Transformer
from shapely import wkt
from shapely.geometry import Point
from shapely.ops import transform

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / 'analysis'


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def run():
    pairs = read(A / 'camera_route_manual_check.csv')
    cameras = {r['camera_id']: r for r in read(ROOT / 'cctv/cctv_info.csv')}
    routes = read(ROOT / 'data/processed/bus_routes.csv')
    points = read(ROOT / 'data/processed/bus_stops.csv')
    project = Transformer.from_crs(4326, 32647, always_xy=True).transform
    for r in routes:
        r['_shape'] = wkt.loads(r['geometry_wkt'])
        r['_metric'] = transform(project, r['_shape'])
    output = []
    for p in pairs:
        c = cameras[p['camera_id']]
        camera = transform(project, Point(float(c['longitude']), float(c['latitude'])))
        candidates = [r for r in routes if r['route_id'] == p['route_id']
                      and r['direction'] == p['nearest_direction']
                      and r['geometry_verified'] == 'True' and r['is_main_direction'] == 'True']
        if not candidates:
            raise ValueError(f'No verified source line: {p["camera_id"]}, {p["route_id"]}')
        line = min(candidates, key=lambda r: camera.distance(r['_metric']))
        distance = camera.distance(line['_metric'])
        named = [s for s in points if s['route_id'] == p['route_id'] and s['map_mid'] == line['map_mid']]
        named_distances = [(camera.distance(transform(project, Point(float(s['lon']), float(s['lat'])))), s) for s in named]
        nearest_distance, nearest = min(named_distances, key=lambda item:item[0]) if named_distances else (None, {})
        conflict = p['camera_id'] in {'529', '572', '1188'}
        flags = []
        if conflict:
            flags.append('Thai_and_English_locations_disagree_use_Thai_and_coordinates')
        if abs(distance-float(p['distance_m'])) > 0.2:
            flags.append('source_distance_differs')
        if distance > 50:
            flags.append('outside_50m')
        note = ('ระยะจาก geometry ต้นฉบับสอดคล้องกับคู่ที่สร้างไว้; ' if abs(distance-float(p['distance_m'])) <= 0.2 else 'ระยะจาก geometry ต่างจากผลเดิม; ')
        note += 'ข้อมูลเส้นทางไม่มีหลักฐานระดับถนนเฉพาะช่วงและไม่มีทิศมุมกล้อง จึงยังยืนยันการมองถนนช่องเดียวกันไม่ได้'
        if conflict:
            note += '; ชื่อสถานที่ภาษาอังกฤษขัดกับภาษาไทย ห้ามใช้ชื่ออังกฤษระบุตำแหน่ง'
        output.append({
            'camera_id': p['camera_id'], 'route_id': p['route_id'],
            'direction': p['nearest_direction'], 'camera_location_th': c['location'],
            'camera_detail_th': c['location_detail'], 'camera_location_en': c['location_en'],
            'distance_recomputed_m': round(distance, 3),
            'distance_difference_m': round(distance-float(p['distance_m']), 3),
            'source_line_name': line['line_name'], 'source_map_title': line['map_title'],
            'source_map_url': 'https://www.google.com/maps/d/viewer?mid='+line['map_mid'],
            'source_geometry_has_z': line['_shape'].has_z,
            'nearest_kml_named_point': nearest.get('stop_name', ''),
            'nearest_kml_named_point_distance_m': round(nearest_distance, 1) if nearest_distance is not None else '',
            'sample_image': f'mapping_review_images/{p["camera_id"]}.jpg',
            'local_review_status': 'reviewed_unresolved',
            'review_method': 'assistant_source_geometry_audit',
            'flags': ';'.join(flags), 'evidence_note': note,
        })
    dest = A / 'camera_route_source_audit.csv'
    with dest.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    summary = {'pairs_reviewed':len(output), 'cameras':len({p['camera_id'] for p in output}),
               'distance_differences_over_0_2m':sum(abs(p['distance_difference_m'])>0.2 for p in output),
               'source_geometry_with_z':sum(p['source_geometry_has_z'] for p in output),
               'location_conflict_cameras':['529','572','1188'],
               'status_counts':dict(Counter(p['local_review_status'] for p in output))}
    (A / 'camera_route_source_audit_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False))


if __name__ == '__main__':
    run()
