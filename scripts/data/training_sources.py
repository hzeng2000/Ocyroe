"""Pinned upstream training sources and first-user prompt extraction."""

from pathlib import Path
import json

from .common import digest, read_jsonl


SOURCES = {
    'nemotron': dict(
        repository='nvidia/Puzzle-KD-Nemotron-Post-Training-Dataset-v2',
        revision='7d7a14dbc1ec673e9fad558785d6d2ccd4651fe8',
        files=['train/*.arrow']),
    'codealpaca': dict(
        repository='sahil2801/CodeAlpaca-20k',
        revision='152bb5e9a29651266b018106053980070a0521a1',
        files=['code_alpaca_20k.json']),
    'sharegpt': dict(
        repository='anon8231489123/ShareGPT_Vicuna_unfiltered',
        revision='192ab2185289094fc556ec8ce5ce1e8e587154ca',
        files=['HTML_cleaned_raw_dataset/sg_90k_part1_html_cleaned.json',
               'HTML_cleaned_raw_dataset/sg_90k_part2_html_cleaned.json']),
    'ultrachat': dict(
        repository='HuggingFaceH4/ultrachat_200k',
        revision='8049631c405ae6576f93f445c6b8166f76f5505a',
        files=['data/train_sft-*.parquet']),
}


def download_sources(cache, names):
    from huggingface_hub import snapshot_download

    sources = {}
    for name in names:
        source = SOURCES[name]
        print(f'Downloading {name} at {source["revision"]}', flush=True)
        directory = Path(snapshot_download(source['repository'], repo_type='dataset',
            revision=source['revision'], allow_patterns=source['files'],
            cache_dir=Path(cache) / 'huggingface', max_workers=4))
        paths = sorted({p for pattern in source['files'] for p in directory.glob(pattern)})
        if not paths:
            raise ValueError(f'No source files found for {name}')
        sources[name] = dict(directory=directory, paths=paths,
            provenance=dict(repository=source['repository'], revision=source['revision'],
                files={p.relative_to(directory).as_posix(): digest(p) for p in paths}))
    return sources


def read_records(path):
    path = Path(path)
    if path.suffix == '.arrow':
        import pyarrow as pa
        with pa.memory_map(str(path), 'r') as source:
            for batch in pa.ipc.open_stream(source):
                yield from batch.to_pylist()
    elif path.suffix == '.parquet':
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(path).iter_batches(batch_size=1024):
            yield from batch.to_pylist()
    elif path.suffix == '.json':
        rows = json.loads(path.read_text())
        if not isinstance(rows, list):
            raise ValueError(f'Expected a JSON array: {path.name}')
        yield from rows
    else:
        yield from read_jsonl(path)


def first_user_prompt(row):
    messages = row.get('messages') or row.get('conversations')
    if messages is not None:
        text = next((m.get('content') or m.get('value') for m in messages
                     if (m.get('role') or m.get('from')) in ('user', 'human')), None)
    elif 'instruction' in row:
        text = row['instruction'] + ('\n' + row['input'] if row.get('input') else '')
    else:
        text = row.get('prompt')
    return text if isinstance(text, str) and text.strip() else None
