"""Show run progress and combine results by target, condition and dataset."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from ocyroe.io import write_json
from common.generation import aborted


def report(runs, output):
    groups = defaultdict(list)
    seen = defaultdict(set)
    configurations = []
    lines = ['# Ocyroe evaluation', '',
             '| Run | Processed / expected | Failed | Status |',
             '|---|---:|---:|---|']
    for directory in map(Path, runs):
        manifest = json.loads((directory / 'manifest.json').read_text())
        c = manifest['config']
        condition = (c['server']['model_path'], c['workload']['thinking'], c['workload']['temperature'])
        processed = failed = 0
        for path in sorted((directory / 'requests').glob('*.json')):
            row = json.loads(path.read_text())
            key = (*condition, row['dataset'], row['mode'])
            if row['id'] in seen[key]:
                raise ValueError(f"Duplicate request ID {row['id']!r} in group {key}")
            seen[key].add(row['id'])
            groups[key].append(row)
            processed += 1
            failed += aborted(row)
        expected = manifest['expected_requests']
        status = 'complete' if processed == expected and failed == 0 else 'incomplete'
        configurations.append(dict(run=str(directory), config=c, processed=processed,
                                   expected=expected, failed=failed, status=status))
        lines.append(f'| {directory} | {processed} / {expected} | {failed} | {status.capitalize()} |')
    summary = []
    lines += ['', 'Processed requests include completed, excluded and failed requests.', '',
              '| Model | Thinking | T | Dataset | Method | Completed / excluded / failed | Decode tok/s | E2E tok/s | TTFT ms | Accepted length | Repetition / truncated |',
              '|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|']
    for (model, thinking, temperature, dataset, method), all_rows in sorted(groups.items()):
        excluded = sum(bool(r.get('excluded')) for r in all_rows)
        failed = sum(aborted(r) for r in all_rows)
        rows = [r for r in all_rows if not r.get('excluded') and not aborted(r)]
        if not rows:
            summary.append(dict(model=model, thinking=thinking, temperature=temperature,
                dataset=dataset, method=method, completed=0, excluded=excluded, failed=failed))
            lines.append(f"| {Path(model).name} | {thinking} | {temperature:g} | {dataset} | {method} | 0 / {excluded} / {failed} | — | — | — | — | — |")
            continue
        decode = sum(r['decode_s'] for r in rows)
        e2e = sum(r['e2e_s'] for r in rows)
        verifies = sum(r['response']['meta_info'].get('spec_verify_ct') or 0 for r in rows)
        accepted = sum((r['response']['meta_info'].get('spec_verify_ct') or 0) *
                       (r['response']['meta_info'].get('spec_accept_length') or 0) for r in rows)
        verify_decode = sum(r['decode_s'] for r in rows if (r['response']['meta_info'].get('spec_verify_ct') or 0) > 0)
        item = dict(model=model, thinking=thinking, temperature=temperature, dataset=dataset, method=method,
            completed=len(rows), excluded=excluded, failed=failed,
            decode_tps=sum(r['after_tokens'] for r in rows)/decode if decode else 0,
            e2e_tps=sum(r['completion_tokens'] for r in rows)/e2e,
            e2e_s=e2e, ttft_ms=1000*statistics.mean(r['ttft_s'] for r in rows),
            mean_output_tokens=statistics.mean(r['completion_tokens'] for r in rows),
            accepted_length=accepted/verifies if verifies else None,
            rounds=int(verifies) if verifies else None,
            round_ms=1000 * verify_decode / verifies if verifies else None,
            repetitions=sum(r['loop_audit']['long_span_loop'] for r in rows),
            truncated=sum((r['response']['meta_info'].get('finish_reason') or {}).get('type')=='length' for r in rows))
        summary.append(item)
        tau = f"{item['accepted_length']:.3f}" if verifies else '—'
        lines.append(f"| {Path(model).name} | {thinking} | {temperature:g} | {dataset} | {method} | {len(rows)} / {excluded} / {failed} | {item['decode_tps']:.2f} | {item['e2e_tps']:.2f} | {item['ttft_ms']:.1f} | {tau} | {item['repetitions']} / {item['truncated']} |")
    lines += ['', 'Decode counts tokens after the first content chunk. E2E measures the model request. '
              'Performance metrics use completed responses.']
    session_lines = []
    for (model, thinking, temperature, dataset, method), rows in sorted(groups.items()):
        for first in [True, False]:
            selected = [r for r in rows if not r.get('excluded') and not aborted(r) and r['suite']=='sessions'
                        and r['first_in_session']==first]
            if selected:
                decode = sum(r['decode_s'] for r in selected)
                rate = sum(r['after_tokens'] for r in selected)/decode if decode else 0
                session_lines.append(f"| {Path(model).name} / thinking={thinking} / T={temperature:g} | {dataset} | {method} | {'first' if first else 'subsequent'} | {len(selected)} | {statistics.mean(r['ttft_s'] for r in selected)*1000:.1f} | {rate:.2f} | {statistics.median(r['cached_tokens'] for r in selected):.0f} |")
    if session_lines:
        lines += ['', '| Model | Dataset | Method | Session call | Calls | TTFT ms | Decode tok/s | Median cached tokens |',
                  '|---|---|---|---|---:|---:|---:|---:|', *session_lines]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    temporary = output/'report.md.tmp'
    try:
        temporary.write_text('\n'.join(lines)+'\n')
        temporary.replace(output/'report.md')
    finally:
        temporary.unlink(missing_ok=True)
    write_json(output/'summary.json', dict(groups=summary, runs=configurations))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', nargs='+', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report(args.runs, args.output)


if __name__ == '__main__':
    main()
