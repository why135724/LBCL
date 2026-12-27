"""Validate and relocate externally supplied accepted feature manifests."""
import hashlib
import json
import math
from pathlib import Path

from .protocol import DATASETS


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def resolve_subject(data_dir, saved_path):
    """Allow a moved manifest if the original file exists beside the manifest."""
    candidate = Path(saved_path)
    candidates = [candidate] if candidate.is_absolute() else [data_dir / candidate]
    candidates.append(data_dir / str(saved_path).replace('\\', '/').split('/')[-1])
    for path in candidates:
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError(f'Subject file unavailable: {saved_path}')


def inspect_data(data_dir, dataset):
    data_dir = Path(data_dir).resolve()
    manifest_path = data_dir / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    spec = DATASETS[dataset]
    classes = spec.get('classes', 2)
    labels = set(range(classes))
    if manifest.get('dataset') != dataset:
        raise ValueError('Manifest dataset does not match the entry script')
    subjects = manifest['subjects']
    if [m['subject'] for m in subjects] != list(range(1, spec['subjects'] + 1)):
        raise ValueError('Expected the locked natural subject order')
    actual = []
    for meta in subjects:
        path = resolve_subject(data_dir, meta['file'])
        if digest(path) != meta['sha256']:
            raise ValueError(f'Subject file SHA256 mismatch: {path.name}')
        obj = json.loads(path.read_text(encoding='utf-8'))
        if obj['subject'] != meta['subject'] or obj['classes'] != classes:
            raise ValueError('Subject or class mismatch')
        pool = {r['trial_id']: r for r in obj['candidate_rows']}
        if len(pool) != len(obj['candidate_rows']):
            raise ValueError('Duplicate candidate trial IDs')
        selected = obj['selected']['URBSS']
        if len(selected) != len(set(selected)) or not set(selected) <= set(pool):
            raise ValueError('Invalid selected IDs')
        if len(selected) != meta['selected_count'] or len(selected) != len(pool) * 7 // 8:
            raise ValueError('Main protocol requires a 7/8 selected subset')
        roles = {s: [r for r in obj['rows'] if r['split'] == s]
                 for s in ('train', 'validation', 'outer_test')}
        if [r['trial_id'] for r in roles['train']] != selected:
            raise ValueError('Training order must match URBSS selection order')
        groups = [set(pool), {r['trial_id'] for r in roles['validation']},
                  {r['trial_id'] for r in roles['outer_test']}]
        if any(groups[i] & groups[j] for i in range(3) for j in range(i)):
            raise ValueError('Candidate, validation and test trial IDs overlap')
        for role, rows in roles.items():
            if not rows or {int(r['output']) for r in rows} != labels:
                raise ValueError(f'{role} must contain all {classes} classes')
            ids = [r['trial_id'] for r in rows]
            if len(ids) != len(set(ids)):
                raise ValueError('Duplicate split trial IDs')
        for row in obj['candidate_rows'] + obj['rows']:
            values = json.loads(row['text'])
            if len(values) != spec['dimension'] or not all(math.isfinite(float(x)) for x in values):
                raise ValueError('Wrong feature dimension or nonfinite feature')
            if int(row['output']) not in labels or row['subject_id'] != obj['subject']:
                raise ValueError('Invalid class label or subject ID')
        if any(pool[r['trial_id']]['text'] != r['text'] or pool[r['trial_id']]['output'] != r['output']
               for r in roles['train']):
            raise ValueError('Selected feature rows disagree with candidate rows')
        actual.append((meta, path))
    return manifest, actual


def relocate_manifest(data_dir, dataset, destination):
    manifest, files = inspect_data(data_dir, dataset)
    manifest['subjects'] = [dict(meta, file=str(path)) for meta, path in files]
    manifest['source_manifest_sha256'] = digest(Path(data_dir) / 'manifest.json')
    write(Path(destination) / 'manifest.json', manifest)
    return manifest
