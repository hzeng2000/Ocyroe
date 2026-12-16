"""Select whole SWE-bench replay episodes that reach long contexts (long-context verification ablation).

Episodes are taken in dataset order. An episode qualifies when its last call reaches 32K input
tokens (by the target tokenizer, read from a completed full-replay run) and it has at least 15
calls in the 32K-40K range. Selection stops once the subset holds 200 such calls.

    python ae/scripts/select_swe_long_subset.py \
        --requests $OCYROE_DATA/evaluation/swe_requests.jsonl \
        --reference-run results/benchmarks/qwen3-4b/swe_requests/thinking-t1/ocyroe \
        --output results/swe-long-subset/swe_long_subset.jsonl
"""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--requests', type=Path, required=True, help='Full SWE-bench replay request file')
    parser.add_argument('--reference-run', type=Path, required=True, help='Completed evaluate.py run on --requests')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    episodes = {}
    for line in args.requests.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        episodes.setdefault(row['episode'], []).append(row)

    def record(row):
        path = args.reference_run / 'requests' / (hashlib.sha256(row['id'].encode()).hexdigest() + '.json')
        return json.loads(path.read_text()) if path.exists() else None

    selected, long_calls = [], 0
    for rows in episodes.values():
        last = record(rows[-1])
        if last is None or last.get('prompt_tokens', 0) < 32768:
            continue
        lengths = [r['prompt_tokens'] for r in map(record, rows) if r is not None and not r.get('excluded')]
        count = sum(32768 <= n < 40960 for n in lengths)
        if count >= 15:
            selected += rows
            long_calls += count
            if long_calls >= 200:
                break
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Replay histories are resolved relative to the request file.
    link = args.output.parent / 'swe_trajectories'
    if link.is_symlink() and not link.exists():
        link.unlink()
    if not link.exists():
        link.symlink_to(args.requests.parent.resolve() / 'swe_trajectories')
    args.output.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in selected))
    print(f'{len(selected)} calls, {long_calls} in 32K-40K')


if __name__ == '__main__':
    main()
