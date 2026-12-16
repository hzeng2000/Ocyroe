"""Trajectory indexing and deterministic training anchors."""

import json
import math
from pathlib import Path
import random

from ..io import digest, read_jsonl, write_json, write_jsonl


def records(paths):
    for path in map(Path, paths):
        if path.is_dir():
            yield from records(sorted(path.glob('*.json')))
        elif path.suffix == '.jsonl':
            with path.open('rb') as stream:
                while True:
                    offset = stream.tell()
                    line = stream.readline()
                    if not line:
                        break
                    if line.strip():
                        yield json.loads(line), dict(path=str(path.resolve()), offset=offset)
        else:
            yield json.loads(path.read_text()), dict(path=str(path.resolve()), offset=None)


def trajectory(meta):
    with open(meta['path'], 'rb') as stream:
        if meta['offset'] is not None:
            stream.seek(meta['offset'])
            row = json.loads(stream.readline())
        else:
            row = json.load(stream)
    return row['input_ids'] + row['output_ids']


def initialize(output, settings, sources):
    output = Path(output)
    settings = dict(settings, trajectory_sources=[str(p.resolve()) for p in map(Path, sources)])
    if (output/'protocol.json').exists():
        cfg = verify(output)
        if any(cfg.get(key) != value for key, value in settings.items()):
            raise ValueError('Training configuration changed; choose a new output directory')
        return cfg
    output.mkdir(parents=True, exist_ok=True)
    train, valid = [], []
    seen = {'train': set(), 'validation': set()}
    for row, location in records(settings['trajectory_sources']):
        if row['split'] not in ('train', 'valid', 'validation'):
            raise ValueError(f"Unknown trajectory split: {row['split']!r}")
        split = 'train' if row['split'] == 'train' else 'validation'
        if row['id'] in seen[split]:
            raise ValueError(f"Duplicate trajectory ID in {split}: {row['id']}")
        seen[split].add(row['id'])
        if len(row['input_ids']) < 1 or len(row['output_ids']) < 2:
            raise ValueError(f"Trajectory {row['id']} needs at least one input token and two output tokens")
        meta = dict(location, id=row['id'], group=row['group'], prompt_tokens=len(row['input_ids']),
                    tokens=len(row['input_ids'])+len(row['output_ids']))
        (train if row['split']=='train' else valid).append(meta)
    if {r['id'] for r in train} & {r['id'] for r in valid}:
        raise ValueError('Training and validation overlap')
    if not train or not valid:
        raise ValueError('Both training and validation trajectories are required')
    train.sort(key=lambda r: r['id'])
    valid.sort(key=lambda r: r['id'])
    for name, rows in [('train', train), ('validation', valid)]:
        write_jsonl(output/f'{name}.jsonl', rows)
    cfg = dict(settings, total_steps=math.ceil(len(train)*settings['epochs']/settings['accumulation_trajectories']),
        index_hashes={n: digest(output/f'{n}.jsonl') for n in ['train', 'validation']},
        initial_hashes={n: digest(Path(settings['initial_head'])/n) for n in ['config.json', 'model.safetensors']},
        trajectories=dict(train=len(train), validation=len(valid)))
    (output/'validation_cache').mkdir(exist_ok=True)
    write_json(output/'protocol.json', cfg)
    return cfg


def verify(output):
    output = Path(output)
    cfg = json.loads((output/'protocol.json').read_text())
    for name, sha in cfg['index_hashes'].items():
        if digest(output/f'{name}.jsonl') != sha:
            raise ValueError(f'Changed training index: {name}')
    return cfg


def plan(cfg, rows):
    result = []
    for epoch in range(cfg['epochs']):
        indices = list(range(len(rows)))
        random.Random(cfg['seed']+epoch).shuffle(indices)
        result.extend((epoch, i) for i in indices)
    return result


def roots(meta, epoch, count, seed):
    positions = range(meta['prompt_tokens'], meta['tokens']-1)
    rng = random.Random(f'{seed}:{epoch}:{meta["id"]}')
    return sorted(rng.sample(positions, min(count, len(positions))))
