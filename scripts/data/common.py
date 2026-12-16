"""Download datasets and record their source revisions."""

import json
from pathlib import Path

import httpx

from ocyroe.io import digest, read_jsonl, write_json, write_jsonl


def download(url, destination):
    destination = Path(destination)
    if destination.is_file():
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + '.part')
    with httpx.stream('GET', url, follow_redirects=True, timeout=120) as response:
        response.raise_for_status()
        with temporary.open('wb') as stream:
            for chunk in response.iter_bytes():
                stream.write(chunk)
    temporary.replace(destination)
    return destination


def record_sources(root, stage, sources, outputs, **details):
    path = Path(root) / 'manifest.json'
    manifest = json.loads(path.read_text()) if path.exists() else {'format': 'ocyroe-inputs-v1', 'stages': {}}
    manifest['stages'][stage] = dict(sources=sources,
        files={str(Path(p).relative_to(root)): digest(p) for p in outputs}, **details)
    write_json(path, manifest)
