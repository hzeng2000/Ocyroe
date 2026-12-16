"""Shared run discovery, request status, training history and JSON output."""

import json


def locate(roots, path):
    """Resolve an archived path against the first root that contains it."""
    for root in roots:
        candidate = root / path
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f'{path} not found under {", ".join(map(str, roots))}')


def records(run):
    for path in sorted((run / 'requests').glob('*.json')):
        yield json.loads(path.read_text())


def failed(row):
    if row.get('excluded'):
        return False
    return bool(row.get('failed')) or (row['response']['meta_info'].get('finish_reason') or {}).get('type') == 'abort'


def completed(row):
    return not row.get('excluded') and not failed(row)


def best_validation(rows):
    if not rows:
        raise ValueError('No validation records; run draft validation before summarizing training')
    return max(rows, key=lambda row: row['native_tree_reference_advance'])


def history(run):
    with (run / 'draft/validation.jsonl').open() as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    return rows, best_validation(rows)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')
