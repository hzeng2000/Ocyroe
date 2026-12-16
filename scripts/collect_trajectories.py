"""Generate target trajectories from the training prompt mixture."""
import argparse
import copy
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import hashlib
import json
from pathlib import Path
import sys
import signal
from threading import Lock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from common.config import load_config, method_config
from ocyroe.io import digest, read_jsonl, write_json, write_jsonl
from common.serving import serving
from common.workloads import Workloads, repetition

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--config', type=Path, required=True)
parser.add_argument('--method', required=True)
parser.add_argument('--draft', type=Path, help='Draft checkpoint; required for ocyroe and draft_training')
parser.add_argument('--prompts', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--gpus', required=True)
parser.add_argument('--thinking', action=argparse.BooleanOptionalAction, required=True)
parser.add_argument('--temperature', type=float, required=True)
parser.add_argument('--shard', type=int, default=0)
parser.add_argument('--shards', type=int, default=1)
parser.add_argument('--concurrency', type=int, default=16, help='Concurrent generation requests')
args = parser.parse_args()
if args.shards <= 0 or not 0 <= args.shard < args.shards:
    parser.error('Require --shards > 0 and 0 <= --shard < --shards')
if args.concurrency <= 0:
    parser.error('--concurrency must be positive')
signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
if args.method in ('ocyroe', 'draft_training') and args.draft is None:
    parser.error(f'--draft is required for --method {args.method}')
config = method_config(load_config(args.config), args.method, draft=args.draft)
config['workload'].update(thinking=args.thinking, temperature=args.temperature)
config['server']['max_running_requests'] = args.concurrency
workloads = Workloads(config)
encoding_lock = Lock()
minimum = config['collection']['min_prompt_tokens']
context_limit = config['server']['context_length'] - config['workload']['context_reserve'] - 2
maximum = min(config['collection']['max_prompt_tokens'], context_limit)
if minimum > maximum:
    parser.error('No prompt length fits the collection limits and context reserve')
rows = [r for i, r in enumerate(read_jsonl(args.prompts)) if i % args.shards == args.shard]
args.output.mkdir(parents=True, exist_ok=True)
manifest = dict(config=config, source_sha256=digest(args.prompts), shard=args.shard,
                shards=args.shards, prompts=len(rows), encoding=workloads.encoding_manifest())
path = args.output/'manifest.json'
if path.exists():
    previous = json.loads(path.read_text())
    expected = copy.deepcopy(manifest)
    for saved in (previous, expected):
        for key in ('max_running_requests', 'disable_radix_cache'):
            saved['config']['server'].pop(key, None)
    if previous != expected:
        raise ValueError('Collection configuration changed; choose a new output directory')
write_json(path, manifest)
(args.output/'complete.json').unlink(missing_ok=True)


def collect(row):
    filename = hashlib.sha256(row['id'].encode()).hexdigest()+'.json'
    path = args.output/'trajectories'/filename
    excluded_path = args.output/'excluded_trajectories'/filename
    existing = path if path.exists() else excluded_path
    record = json.loads(existing.read_text()) if existing.exists() else None
    if record is not None and (record.get('finish_reason') or {}).get('type') == 'abort':
        existing.unlink()
        record = None
    if record is None:
        with encoding_lock:
            ids = workloads.token_ids(row)
        if not minimum <= len(ids) <= maximum:
            return False, dict(id=row['id'], group=row['group'], split=row['split'],
                prompt_tokens=len(ids), reason='context_capacity' if len(ids) > context_limit else 'prompt_length')
        workload = config['workload']
        sampling = {key: workload[key] for key in ('temperature', 'top_p', 'top_k')}
        sampling.update(sampling_seed=row.get('generation_seed', workload['seed']),
            max_new_tokens=config['server']['context_length']-len(ids)-workload['context_reserve'])
        response = client.post('/generate', json=dict(input_ids=ids, sampling_params=sampling))
        response.raise_for_status()
        result = response.json()
        if 'error' in result:
            raise RuntimeError(result['error'])
        meta = result['meta_info']
        if meta['prompt_tokens'] != len(ids):
            raise ValueError(f"Prompt token count mismatch: {row['id']}")
        if (meta.get('finish_reason') or {}).get('type') == 'abort':
            raise RuntimeError(f"Generation aborted: {row['id']}")
        record = dict(row, input_ids=ids, prompt_tokens=len(ids), output_ids=result['output_ids'],
            text=result['text'], loop_audit=repetition(result['text']),
            finish_reason=result['meta_info']['finish_reason'], sampling=sampling)
        print(f"Generated {row['id']}: {len(record['output_ids'])} tokens", flush=True)
    reason = None
    if record['loop_audit']['long_span_loop']:
        reason = 'repetition'
    elif len(record['output_ids']) < 2:
        reason = 'no_supervised_root'
    if reason:
        if not excluded_path.exists():
            write_json(excluded_path, record)
        path.unlink(missing_ok=True)
        return True, dict(id=row['id'], group=row['group'], split=row['split'],
            prompt_tokens=record['prompt_tokens'], reason=reason)
    elif not path.exists():
        write_json(path, record)
    return True, None


excluded = []
generated = 0
pool = ThreadPoolExecutor(max_workers=args.concurrency)
try:
    with serving(config, args.output, args.gpus) as client:
        pending_rows = iter(rows)
        pending = {pool.submit(collect, row) for _, row in zip(range(args.concurrency), pending_rows)}
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                completed, rejection = future.result()
                generated += completed
                if rejection:
                    excluded.append(rejection)
                row = next(pending_rows, None)
                if row is not None:
                    pending.add(pool.submit(collect, row))
finally:
    # Stop the server before joining workers so blocked generation sockets close.
    pool.shutdown(wait=True, cancel_futures=True)
write_jsonl(args.output/'excluded.jsonl', excluded)
accepted = len(rows)-len(excluded)
write_json(args.output/'complete.json', dict(completed=True, requests=generated, accepted=accepted, excluded=len(excluded)))
print(f'Collected {accepted} training trajectories; excluded {len(excluded)} prompts or responses', flush=True)
