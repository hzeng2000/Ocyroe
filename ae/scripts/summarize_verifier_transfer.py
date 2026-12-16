"""Summarize decomposed verification on tree baselines over a shared episode selection.

Use --pair METHOD=REF_DIR:PREFIX_DIR repeatedly to compare common completed episodes,
optionally restricted by --prompts <json>, or --config <toml> --root <dir> for archives.
"""

import argparse
import json
from pathlib import Path
import tomllib

from common import completed, locate, records, write_json


def selected(roots, runs, selection):
    count = tokens = 0
    seconds = 0.0
    seen = set()
    for run in runs:
        for row in records(locate(roots, run)):
            ep = row['episode']
            if ep in selection and completed(row):
                if ep in seen:
                    raise ValueError(f'Duplicate completed episode {ep} across runs: {runs}')
                seen.add(ep)
                count += 1
                tokens += row['after_tokens']
                seconds += row['decode_s']
    if not count:
        raise ValueError(f'No completed episodes in the selection for runs: {runs}')
    if seconds <= 0:
        raise ValueError(f'Decode time must be positive for runs: {runs}')
    return dict(completed=count, decode_tps=tokens / seconds, after_tokens=tokens, decode_s=seconds, runs=runs)


def pair_argument(value):
    method, separator, directories = value.partition('=')
    reference, colon, prefix = directories.partition(':')
    if not separator or not method or not colon or not reference or not prefix:
        raise argparse.ArgumentTypeError('Expected METHOD=REF_DIR:PREFIX_DIR')
    return dict(method=method, reference=[reference], prefix=[prefix])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--pair', type=pair_argument, action='append', metavar='METHOD=REF_DIR:PREFIX_DIR',
                        help='Compare common completed episodes (repeatable)')
    source.add_argument('--config', type=Path)
    parser.add_argument('--root', type=Path, nargs='+', action='extend', help='Archive roots, searched in order')
    parser.add_argument('--prompts', type=Path, help='JSON array of episode IDs to include in --pair comparisons')
    parser.add_argument('--expected-count', type=int, help='Require exactly this many common completed episodes per method')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.config:
        if not args.root:
            parser.error('--config requires --root')
        if args.prompts:
            parser.error('--prompts requires --pair')
        config = tomllib.loads(args.config.read_text())
        entries = config['methods']
        roots = args.root
        config_selection = config.get('selection')
    else:
        if args.root:
            parser.error('--root requires --config')
        entries = args.pair
        if len({entry['method'] for entry in entries}) != len(entries):
            parser.error('Each --pair must name a distinct method')
        roots = [Path('.')]
        config_selection = None
        prompts = set(json.loads(args.prompts.read_text())) if args.prompts else None
    methods = []
    for entry in entries:
        if config_selection is not None:
            selection = config_selection
        else:
            reference_ids = {
                row['episode']
                for run in entry['reference']
                for row in records(locate(roots, run))
                if completed(row)
            }
            prefix_ids = {
                row['episode']
                for run in entry['prefix']
                for row in records(locate(roots, run))
                if completed(row)
            }
            shared = reference_ids & prefix_ids
            selection = sorted(shared if (args.config or prompts is None) else shared & prompts)
            if not selection:
                raise ValueError(f"{entry['method']}: no common completed episodes in the selection")
        if args.expected_count is not None and len(selection) != args.expected_count:
            raise ValueError(f"{entry['method']}: expected {args.expected_count} episodes, found {len(selection)}")
        reference = selected(roots, entry['reference'], set(selection))
        prefix = selected(roots, entry['prefix'], set(selection))
        if args.expected_count is not None:
            for side, stats in (('reference', reference), ('prefix', prefix)):
                if stats['completed'] != args.expected_count:
                    raise ValueError(
                        f"{entry['method']} ({side}): expected {args.expected_count} completed episodes, found {stats['completed']}"
                    )
        if reference['decode_tps'] <= 0:
            raise ValueError(f"{entry['method']}: reference decode_tps must be positive")
        methods.append(dict(method=entry['method'], selection=selection, reference=reference,
                            prefix=prefix, speedup=prefix['decode_tps'] / reference['decode_tps']))
    write_json(args.output, dict(methods=methods))


if __name__ == '__main__':
    main()
