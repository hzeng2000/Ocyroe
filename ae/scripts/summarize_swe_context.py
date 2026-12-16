"""Bucket completed SWE replay calls by input length, optionally paired by request ID.

Use --run METHOD=DIR repeatedly, or --config <toml> --root <dir> for archived runs.
--paired compares only IDs completed in every run;
processed/excluded/failed still describe all input records in each method.
"""

import argparse
from pathlib import Path
import tomllib

from common import completed, failed, locate, records, write_json

BINS = [(0, 16384), (16384, 32768), (32768, 40960)]


def add_request(out, row):
    """Accumulate only numeric totals; do not retain replay histories or responses."""
    meta = row['response']['meta_info']
    out['requests'] += 1
    for key in ('after_tokens', 'decode_s', 'e2e_s', 'ttft_s'):
        out[key] += row[key]
    out['output_tokens'] += row['completion_tokens']
    out['verifies'] += meta.get('spec_verify_ct') or 0
    out['accepted'] += (meta.get('spec_verify_ct') or 0) * (meta.get('spec_accept_length') or 0)
    out['repetitions'] += row['loop_audit']['long_span_loop']
    out['truncated'] += meta['finish_reason']['type'] == 'length'


def rates(out):
    """Token-weighted decode statistics, following scripts/report.py."""
    count = out['requests']
    out.update(decode_tps=out['after_tokens'] / out['decode_s'] if out['decode_s'] else 0,
               e2e_tps=out['output_tokens'] / out['e2e_s'] if out['e2e_s'] else 0,
               mean_e2e_s=out['e2e_s'] / count if count else None,
               ttft_ms=1000 * out['ttft_s'] / count if count else None,
               accepted_length=out['accepted'] / out['verifies'] if out['verifies'] else None,
               round_ms=1000 * out['decode_s'] / out['verifies'] if out['verifies'] else None)
    return out


def summarize(runs, paired=False):
    shared_ids = None
    if paired:
        for run in runs.values():
            ids = {row['id'] for row in records(run) if completed(row)}
            shared_ids = ids if shared_ids is None else shared_ids & ids
    methods = {}
    for method, run in runs.items():
        bins = [dict(requests=0, after_tokens=0, decode_s=0, output_tokens=0, e2e_s=0, ttft_s=0,
                     verifies=0, accepted=0, repetitions=0, truncated=0) for _ in BINS]
        counts = dict(processed=0, excluded=0, failed=0)
        for row in records(run):
            counts['processed'] += 1
            counts['excluded'] += bool(row.get('excluded'))
            counts['failed'] += failed(row)
            if not completed(row) or (shared_ids is not None and row['id'] not in shared_ids):
                continue
            for bucket, (lo, hi) in zip(bins, BINS):
                if lo <= row['prompt_tokens'] < hi:
                    add_request(bucket, row)
                    break
        methods[method] = dict(**counts, groups=[rates(bucket) for bucket in bins])
    return dict(bins=BINS, methods=methods)


def run_argument(value):
    method, separator, directory = value.partition('=')
    if not separator or not method or not directory:
        raise argparse.ArgumentTypeError('Expected METHOD=DIR')
    return method, Path(directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--run', type=run_argument, action='append', help='METHOD=DIR (repeatable)')
    source.add_argument('--config', type=Path)
    parser.add_argument('--root', type=Path, nargs='+', action='extend', help='Archive roots, searched in order')
    parser.add_argument('--paired', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.config:
        if not args.root:
            parser.error('--config requires --root')
        config = tomllib.loads(args.config.read_text())
        runs = {method: locate(args.root, path) for method, path in config['runs'].items()}
    else:
        if args.root:
            parser.error('--root requires --config')
        runs = dict(args.run)
        if len(runs) != len(args.run):
            parser.error('Each --run must name a distinct method')
    write_json(args.output, summarize(runs, args.paired))


if __name__ == '__main__':
    main()
