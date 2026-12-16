"""Measure closed-loop steady-state serving throughput at fixed concurrency levels.

For each concurrency C, C client workers keep one request each in flight, drawing prompts
from the dataset in order and starting a new request as soon as one finishes. After all C
requests are decoding, the benchmark waits for a warmup period and then counts tokens
emitted during a fixed window. Scheduler decode-batch logs from the window record how many
requests were running and queued, so a run can be checked for queueing.
"""

import argparse
from collections import Counter
import copy
import json
from pathlib import Path
import re
import signal
import sys
import threading
import time

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from common.config import ROOT, load_config, method_config
from common.generation import flush, generate, sse_lines
from common.serving import serving
from common.workloads import EvaluationInputs, repetition
from ocyroe.io import digest, write_json


def stream(client, ids, row, config, stop, window, worker, started):
    """Stream one request and record the monotonic time and size of every token delta."""
    workload = config['workload']
    sampling = {key: workload[key] for key in ['temperature', 'top_p', 'top_k']}
    sampling.update(max_new_tokens=config['server']['context_length'] - len(ids) - workload['context_reserve'],
                    sampling_seed=workload['seed'])
    rid = f"{config['method']}-w{worker}-{row['seq']}-{time.time_ns()}"
    begin, previous, first, final, chunks, cut = time.monotonic(), 0, None, None, [], False
    with client.stream('POST', '/generate', json=dict(input_ids=ids, rid=rid, stream=True,
                                                      sampling_params=sampling)) as response:
        response.raise_for_status()
        for line in sse_lines(response):
            if not line.startswith('data:'):
                continue
            value = line[5:].strip()
            if value == '[DONE]':
                break
            item = json.loads(value)
            if 'error' in item:
                raise RuntimeError(item)
            now = time.monotonic()
            count = item['meta_info']['completion_tokens']
            if first is None and count > 0:
                first = now
                started[worker].set()
            if count > previous:
                chunks.append((now, count - previous))
                previous = count
            final = item
            if (item['meta_info'].get('finish_reason') or {}).get('type') == 'abort':
                raise RuntimeError(f'Generation aborted: {rid}')
            # Stop draining long requests 45 s after the window closes.
            if stop.is_set() and window['end'] is not None and now > window['end'] + 45:
                cut = True
                break
    meta = final['meta_info'] if final else {}
    return dict(worker=worker, seq=row['seq'], id=row['id'], start=begin, first=first, end=time.monotonic(),
                completion_tokens=meta.get('completion_tokens', previous),
                spec_verify_ct=meta.get('spec_verify_ct', 0), spec_accept_length=meta.get('spec_accept_length'),
                finish_reason=(meta.get('finish_reason') or {}).get('type'), cut_after_window=cut,
                loop_audit=repetition(final['text']) if final and not cut else None, chunks=chunks)


def scheduler_histograms(log, start, end):
    running, queued = Counter(), Counter()
    with open(log, 'rb') as handle:
        handle.seek(start)
        text = handle.read(end - start).decode('utf-8', errors='ignore')
    for line in text.splitlines():
        match = re.search(r'Decode batch.*#running-req: (\d+),.*#queue-req: (\d+)', line)
        if match:
            running[match.group(1)] += 1
            queued[match.group(2)] += 1
    order = lambda counts: dict(sorted(counts.items(), key=lambda item: int(item[0])))
    return order(running), order(queued)


def measure(client, prompts, config, concurrency, warmup, duration, log):
    flush(client)
    stop, window = threading.Event(), dict(end=None)
    started = [threading.Event() for _ in range(concurrency)]
    lock, cursor, records, errors = threading.Lock(), [0], [], []

    def work(worker):
        try:
            while not stop.is_set():
                with lock:
                    seq = cursor[0]
                    cursor[0] += 1
                seed, ids = prompts[seq % len(prompts)]
                local = copy.deepcopy(config)
                local['workload']['seed'] = seed.get('generation_seed', config['workload']['seed'])
                record = stream(client, ids, dict(id=seed['id'], seq=seq), local, stop, window, worker, started)
                with lock:
                    records.append(record)
        except Exception as error:
            errors.append((worker, repr(error)))
            stop.set()

    threads = [threading.Thread(target=work, args=(w,), daemon=True) for w in range(concurrency)]
    for thread in threads:
        thread.start()
    try:
        deadline = time.monotonic() + 90
        for worker, event in enumerate(started):
            while not event.wait(timeout=0.1):
                if errors:
                    raise RuntimeError(f'C={concurrency}: worker error: {errors}')
                if time.monotonic() >= deadline:
                    raise RuntimeError(f'C={concurrency}: worker {worker} did not start within 90 s')

        def wait_until(moment):
            while time.monotonic() < moment:
                if errors:
                    raise RuntimeError(f'C={concurrency}: worker error: {errors}')
                time.sleep(0.1)

        wait_until(time.monotonic() + warmup)
        log_start = log.stat().st_size
        start = time.monotonic()
        window['end'] = end = start + duration
        wait_until(end)
        log_end = log.stat().st_size
        stop.set()
        deadline = time.monotonic() + 65
        for thread in threads:
            thread.join(timeout=max(0, deadline - time.monotonic()))
        if any(thread.is_alive() for thread in threads):
            raise RuntimeError(f'C={concurrency}: workers did not stop within 65 s')
        if errors:
            raise RuntimeError(f'C={concurrency}: worker error: {errors}')

    finally:
        stop.set()

    tokens = [0] * concurrency
    for record in records:
        tokens[record['worker']] += sum(n for at, n in record['chunks'] if start <= at < end)
    # Average number of requests in flight during the window.
    events = sorted(e for r in records for e in ((max(r['start'], start), 1), (min(r['end'], end), -1))
                    if min(r['end'], end) > max(r['start'], start))
    active = area = full = 0
    previous = start
    for moment, change in events:
        area += active * (moment - previous)
        full += (moment - previous) if active >= concurrency else 0
        active, previous = active + change, moment
    overlapping = [r for r in records if r['end'] > start and r['start'] < end and not r['cut_after_window']]
    verify = sum(r['spec_verify_ct'] or 0 for r in overlapping)
    accepted = sum((r['spec_accept_length'] or 0) * (r['spec_verify_ct'] or 0) for r in overlapping)
    running, queued = scheduler_histograms(log, log_start, log_end)
    return dict(method=config['method'], concurrency=concurrency, warmup_s=warmup, window_s=duration,
                window_tokens=sum(tokens), steady_tps=sum(tokens) / duration, per_worker_tokens=tokens,
                avg_active_slots=area / duration, full_slot_coverage_s=full,
                overlapping_completed_reqs=len(overlapping),
                cut_after_window_reqs=sum(r['cut_after_window'] for r in records),
                completed_within_window=sum(start <= r['end'] <= end for r in overlapping),
                accepted_length=accepted / verify if verify else None, verify_ct=verify,
                truncated=sum(r['finish_reason'] == 'length' for r in overlapping),
                repetitions=sum(bool((r['loop_audit'] or {}).get('long_span_loop')) for r in overlapping),
                server_running_req_hist=running, server_queue_req_hist=queued)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--method', required=True)
    parser.add_argument('--draft', type=Path, help='Draft checkpoint; required for ocyroe and draft_training')
    parser.add_argument('--data', type=Path, required=True, help='Prompt dataset (independent prompts)')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpus', required=True, help='Explicit physical GPU IDs')
    parser.add_argument('--thinking', action=argparse.BooleanOptionalAction, required=True)
    parser.add_argument('--temperature', type=float, required=True)
    parser.add_argument('--concurrency', type=int, nargs='+', default=[1, 2, 4, 8])
    parser.add_argument('--warmup-s', type=float, default=20)
    parser.add_argument('--window-s', type=float, default=300)
    parser.add_argument('--tree-budget', type=int, help='Draft-tree node budget for DominoTree-style methods')
    parser.add_argument('--port', type=int, help='Server port, for running several benchmarks side by side')
    args = parser.parse_args()
    if args.method in ('ocyroe', 'draft_training') and args.draft is None:
        parser.error(f'--draft is required for --method {args.method}')

    config = method_config(load_config(args.config), args.method, draft=args.draft)
    config['workload'].update(thinking=args.thinking, temperature=args.temperature)
    # Admit more requests than the client keeps in flight so the scheduler never queues them.
    config['server'].update(max_running_requests=max(16, 2 * max(args.concurrency)), disable_radix_cache=True)
    if args.port is not None:
        config['server'].update(port=args.port, nccl_port=args.port + 1000)
    if args.tree_budget is not None:
        config.setdefault('environment', {})['DOMINOTREE_TREE_BUDGET'] = str(args.tree_budget)
    inputs = EvaluationInputs(config, [args.data.resolve()])
    if list(inputs.groups) != ['prompts']:
        parser.error('Concurrency benchmarks use independent prompts')
    prompts = [(seed, inputs.token_ids(seed, inputs.messages(seed))) for seed in inputs.groups['prompts']]
    prompts = [(seed, ids) for seed, ids in prompts
               if len(ids) + config['workload']['context_reserve'] < config['server']['context_length']]
    if not prompts:
        raise ValueError('No prompts fit the model context capacity')

    args.output.mkdir(parents=True, exist_ok=True)
    manifest = dict(config=config, physical_gpus=args.gpus,
        concurrency=args.concurrency, warmup_s=args.warmup_s, window_s=args.window_s,
        tree_budget=args.tree_budget, prompts=len(prompts), input_hashes=inputs.source_hashes(),
        source_code={str(p.relative_to(ROOT)): digest(p)
                     for directory in (ROOT / 'src/ocyroe', ROOT / 'scripts') for p in sorted(directory.rglob('*.py'))})
    manifest_path = args.output / 'manifest.json'
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        expected = copy.deepcopy(manifest)
        for item in (previous, expected):
            item.pop('concurrency', None)
            for key in ('port', 'nccl_port', 'max_running_requests'):
                item['config']['server'].pop(key, None)
        if previous != expected:
            raise ValueError('Concurrency run manifest changed; choose a new output directory')
    write_json(manifest_path, manifest)
    (args.output / 'complete.json').unlink(missing_ok=True)
    with serving(config, args.output, args.gpus) as client:
        seed, ids = prompts[0]
        write_json(args.output / 'warmup.json',
                   generate(client, ids, dict(id='warmup'), config['method'], config, max_new_tokens=32))
        settings = config['server']
        connections = max(64, max(args.concurrency) + 4)
        limits = httpx.Limits(max_connections=connections, max_keepalive_connections=connections)
        with httpx.Client(base_url=f"http://{settings['host']}:{settings['port']}", timeout=3600,
                          trust_env=False, limits=limits) as pool:
            for concurrency in args.concurrency:
                path = args.output / f'c{concurrency}.json'
                if path.exists():
                    continue
                result = measure(pool, prompts, config, concurrency, args.warmup_s, args.window_s,
                                 args.output / 'server.log')
                result['tree_budget'] = args.tree_budget
                write_json(path, result)
                print(f"{config['method']} C={concurrency}: {result['steady_tps']:.1f} tok/s, "
                      f"tau={result['accepted_length']}, running={result['server_running_req_hist']}, "
                      f"queued={result['server_queue_req_hist']}", flush=True)
    write_json(args.output / 'complete.json', dict(completed=True))


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    main()
