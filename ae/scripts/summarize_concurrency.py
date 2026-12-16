"""Summarize benchmark_concurrency.py runs (Table 11, Figure 4b, MATH-500 bars of Figure 2c).

    python ae/scripts/summarize_concurrency.py --runs results/concurrency/qwen3-4b/thinking-t1 \
        --output results/paper-data/concurrency.json

``--runs`` holds one output directory per method, e.g. ``ocyroe``, ``ocyroe-b16``, ``dspark``.
"""

import argparse
import json
from pathlib import Path
import re

from common import write_json

FIELDS = ['steady_tps', 'window_tokens', 'avg_active_slots', 'accepted_length', 'overlapping_completed_reqs',
          'completed_within_window', 'truncated', 'repetitions', 'server_running_req_hist',
          'server_queue_req_hist', 'tree_budget']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = dict(source=str(args.runs), results={})
    for run in sorted(p for p in args.runs.iterdir() if p.is_dir() and (p / 'manifest.json').exists()):
        files = sorted((p for p in run.glob('c*.json') if p.is_file() and re.fullmatch(r'c\d+', p.stem)),
                       key=lambda p: int(p.stem[1:]))
        out['results'][run.name] = {f.stem[1:]: {k: v for k, v in json.loads(f.read_text()).items() if k in FIELDS}
                                    for f in files}
    write_json(args.output, out)


if __name__ == '__main__':
    main()
