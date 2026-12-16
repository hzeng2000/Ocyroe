"""Download official SWE trajectories and index assistant calls."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import httpx

from .common import digest, download, record_sources, write_jsonl

SWE_RUN = '20250802_mini-v1.0.0_qwen3-coder-480b-a35b-instruct'
SWE_BUCKET = 'https://swe-bench-submissions.s3.amazonaws.com'
SWE_PREFIX = f'bash-only/{SWE_RUN}/trajs/'
def prepare_swe(root, cache):
    parameters = {'list-type': '2', 'prefix': SWE_PREFIX}
    entries = []
    with httpx.Client(timeout=120, follow_redirects=True) as client:
        while True:
            response = client.get(SWE_BUCKET, params=parameters)
            response.raise_for_status()
            tree = ET.fromstring(response.content)
            for item in tree.findall('{*}Contents'):
                key = item.findtext('{*}Key')
                if key.endswith('.traj.json'):
                    entries.append((key, int(item.findtext('{*}Size'))))
            token = tree.findtext('{*}NextContinuationToken')
            if not token:
                break
            parameters['continuation-token'] = token
    destination = root / 'evaluation/swe_trajectories'
    def fetch(entry):
        key, size = entry
        path = download(SWE_BUCKET + '/' + key, destination / Path(key).name)
        if path.stat().st_size != size:
            raise ValueError(f'Incomplete SWE trajectory: {path.name}')
        return path
    with ThreadPoolExecutor(max_workers=8) as pool:
        paths = sorted(pool.map(fetch, entries))
    def index(path):
        trajectory = json.loads(path.read_text())
        ident = trajectory['instance_id']
        sha256 = digest(path)
        rows, turn = [], 0
        for i, message in enumerate(trajectory['messages']):
            if message['role'] != 'assistant':
                continue
            row = dict(id=f'swe_verified:{ident}:turn{turn}', episode=f'swe_verified:{ident}',
                kind='code_agent', dataset='SWE-bench-Verified/replay', task_id=ident, turn=turn,
                source_file=path.name, source_sha256=sha256, message_index=i)
            rows.append(row)
            turn += 1
        return ident, rows
    with ThreadPoolExecutor(max_workers=4) as pool:
        episodes = []
        for item in pool.map(index, paths):
            episodes.append(item)
            if len(episodes) % 25 == 0:
                print(f'Indexed {len(episodes)}/{len(paths)} SWE trajectories', flush=True)
    episodes.sort(key=lambda item: item[0])
    rows = [row for _, items in episodes for row in items]
    path = root / 'evaluation/swe_requests.jsonl'
    write_jsonl(path, rows)
    record_sources(root, 'swe-bench', {'run': SWE_RUN, 'url': SWE_BUCKET + '/' + SWE_PREFIX,
        'index_policy': 'all recorded assistant calls'},
        [path, *paths], trajectories=len(paths), calls=len(rows),
        selection='All recorded calls; target-specific eligibility is evaluated at runtime')
    return rows
