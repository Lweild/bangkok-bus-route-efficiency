"""Package the executed notebook and reproducible inputs/outputs for person 5."""
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def run():
    metadata = json.loads((ROOT/'data/processed/modeling/model_metadata.json').read_text(encoding='utf-8'))
    for relative, digest in metadata['sources'].items():
        if hashlib.sha256((ROOT/relative).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Source changed since scoring; rerun notebook: {relative}')
    notebook=json.loads((ROOT/'analysis/route_congestion_model.ipynb').read_text(encoding='utf-8'))
    provenance = notebook['metadata'].get('model_provenance', {})
    if any(provenance.get(key) != metadata[key] for key in ['sources','config','primary_scenario']):
        raise ValueError('Notebook provenance differs from scores; rerun build_modeling_notebook.py')
    code_cells=[c for c in notebook['cells'] if c['cell_type']=='code']
    if any(c['execution_count'] is None or any(o['output_type']=='error' for o in c['outputs']) for c in code_cells):
        raise ValueError('Notebook has not completed successfully')
    paths = ['analysis/route_congestion_model.ipynb','analysis/route_congestion_model.py',
             'analysis/plot_route_scores.py','analysis/build_modeling_notebook.py',
             'analysis/package_person4_handoff.py','analysis/requirements-modeling.txt',
             'analysis/PERSON5_HANDOFF.md','analysis/MAPPING_REVIEW.md',
             'analysis/camera_route_ai_review.csv','analysis/camera_route_manual_check.csv',
             'analysis/camera_road_review.csv','analysis/camera_route_source_audit.csv',
             'analysis/camera_route_source_audit_summary.json',
             'data/processed/cleaned_dataset.csv','data/processed/camera_route_mapping.csv',
             'data/processed/bus_routes.csv']
    files = [ROOT/p for p in paths]
    files += sorted((ROOT/'data/processed/modeling').glob('*'))
    files += sorted((ROOT/'analysis/modeling_figures').glob('*.png'))
    manifest = {str(p.relative_to(ROOT)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    dest=ROOT/'deliverables/person4_to_person5.zip'
    dest.parent.mkdir(exist_ok=True)
    temp=dest.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in files:z.write(p,p.relative_to(ROOT))
        z.writestr('PACKAGE_CONTENTS.json',json.dumps(manifest,indent=2))
    with zipfile.ZipFile(temp) as z:
        if z.testzip() is not None:raise ValueError('ZIP integrity failure')
    temp.replace(dest)
    print(f'Packaged {len(files)} files plus manifest: {dest} ({dest.stat().st_size/1e6:.2f} MB)')


if __name__=='__main__':run()
