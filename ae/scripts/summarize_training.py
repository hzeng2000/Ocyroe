"""Summarize training corpora, protocols and checkpoints selected by validation advance."""

import argparse
import json
from pathlib import Path

from common import history, write_json


def line_count(path):
    with path.open() as stream:
        return sum(1 for line in stream if line.strip())


def summarize(target, mode, run):
    protocol = json.loads((run / 'protocol.json').read_text())
    _, best = history(run)
    return dict(target=target, mode=mode, train_trajectories=line_count(run / 'train.jsonl'),
                val_trajectories=line_count(run / 'validation.jsonl'), block_size=protocol['block_size'],
                tree_budget=protocol['validation_tree_budget'], best_step=best['step'],
                val_advance=best['native_tree_reference_advance'], val_kl=best['kl'])


def run_argument(value):
    parts = value.split(':', 2)
    if len(parts) != 3 or not all(parts):
        raise argparse.ArgumentTypeError('Expected TARGET:MODE:DIR')
    return parts[0], parts[1], Path(parts[2])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=run_argument, action='append', required=True,
                        help='TARGET:MODE:DIR (repeatable; output preserves this order)')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, dict(runs=[summarize(*run) for run in args.run]))


if __name__ == '__main__':
    main()
