"""Collect benchmark summaries and quality scores into benchmarks.json.

Collect only temperature == 1.0 runs. Scan --results DIR [DIR ...], optionally
with --quality-dir DIR, or use --archive with --root DIR for an ordered archived
run list. Only archive mode lets later runs replace earlier groups.
Component and mode-transfer experiments use Qwen3-4B thinking MATH-500, except
the nonthinking transfer. In scans, opposite-mode *-draft directories identify
mode transfer unless --mode-transfer-thinking / --mode-transfer-nonthinking
specify the runs for those inference modes. Regular methods supply the component ablation.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import tomllib

from common import completed, locate, records, write_json

COMPONENT_METHODS = dict(baseline='dominotree', draft_training='draft_training',
                         prefix_verification='prefix_verification', full='ocyroe')


def run_key(path):
    """Match archived absolute paths across hosts by their results-relative path."""
    parts = Path(path).parts
    if 'results' in parts:
        last = max(i for i, part in enumerate(parts) if part == 'results')
        return str(Path(*parts[last:]))
    return str(Path(path).resolve())


def quality_index(directories):
    index = defaultdict(list)
    for directory in directories:
        for path in sorted(directory.rglob('*.json')):
            quality = json.loads(path.read_text())
            if isinstance(quality, dict) and 'run' in quality:
                index[run_key(quality['run'])].append((path, quality))
    return index


def quality_fields(quality):
    if 'metrics' in quality:
        metrics = quality['metrics']
        detail = metrics['detail']['pass@1']
        return dict(correct=sum(value == 1.0 for value in detail.values()), scored=len(detail),
                    accuracy=metrics['pass@1'], pass_at_1=metrics['pass@1'])
    return {key: quality[key] for key in ('correct', 'scored', 'accuracy', 'pass_at_1') if key in quality}


def collect(run, source, external_quality):
    qualities = [(path, json.loads(path.read_text())) for path in sorted(run.glob('quality*.json'))]
    qualities += external_quality.get(run_key(source), [])
    for group in json.loads((run / 'summary.json').read_text())['groups']:
        if group['temperature'] != 1.0:
            continue
        result = dict(group, source=str(source))
        for path, quality in qualities:
            dataset = ('LiveCodeBench-v6' if 'metrics' in quality else
                       quality.get('dataset', path.stem.removeprefix('quality-')))
            if dataset.casefold() != group['dataset'].casefold():
                continue
            if quality.get('method', group['method']) != group['method']:
                continue
            if quality.get('thinking', group['thinking']) != group['thinking']:
                continue
            result.update(quality_fields(quality), quality_source=str(path))
        yield result


def with_rounds(group, run):
    """Only old archived summaries require reading request-level verification counts."""
    if 'rounds' in group and 'round_ms' in group:
        return group
    verifies = 0
    decode = 0.0
    for row in records(run):
        if row['dataset'] == group['dataset'] and row['mode'] == group['method'] and completed(row):
            verifies += row['response']['meta_info'].get('spec_verify_ct', 0)
            decode += row['decode_s']
    return dict(group, rounds=int(verifies) if verifies else None,
                round_ms=1000 * decode / verifies if verifies else None)


def target_size(group):
    target = re.search(r'(?<!\d)(4B|8B|14B)(?!\w)', Path(group['model']).name)
    return target.group() if target else None


def add_unique(groups, key, group, label):
    if key in groups:
        raise ValueError(f"Conflicting runs for {label}: {groups[key]['source']} and {group['source']}")
    groups[key] = group


def add_model(models, group, strict=False):
    target = target_size(group)
    if target:
        mode = 'thinking' if group['thinking'] else 'nonthinking'
        methods = models.setdefault(target, {}).setdefault(mode, {})
        datasets = methods.setdefault(group['method'], {})
        if strict:
            add_unique(datasets, group['dataset'], group, (target, mode, group['method'], group['dataset']))
        else:
            datasets[group['dataset']] = group


def collect_archive(roots, config):
    quality = quality_index([locate(roots, path) for path in config['quality_dirs']])
    out = dict(models={}, component_ablation={}, mode_transfer={})
    for source in config['runs']:
        for group in collect(locate(roots, source), source, quality):
            add_model(out['models'], group)
    for section in ('component_ablation', 'mode_transfer'):
        for key, source in config[section].items():
            run = locate(roots, source)
            method = COMPONENT_METHODS[key] if section == 'component_ablation' else 'ocyroe'
            group = next(g for g in collect(run, source, quality)
                         if g['dataset'] == 'MATH-500' and g['method'] == method)
            out[section][key] = with_rounds(group, run) if section == 'component_ablation' else group
    return out


def collect_scan(results, quality_dirs, mode_transfer_thinking=None, mode_transfer_nonthinking=None):
    quality = quality_index(quality_dirs)
    out = dict(models={}, component_ablation={}, mode_transfer={})
    component_keys = {method: key for key, method in COMPONENT_METHODS.items()}
    transfers = {mode: path.resolve() for mode, path in
                 (('thinking', mode_transfer_thinking), ('nonthinking', mode_transfer_nonthinking)) if path}
    for mode, run in transfers.items():
        if not (run / 'manifest.json').exists():
            raise ValueError(f'{mode} mode-transfer run has no manifest.json: {run}')
    paths = {path.resolve() for directory in results for path in directory.rglob('summary.json')}
    paths.update(run / 'summary.json' for run in transfers.values())
    for path in sorted(paths):
        run = path.parent
        if not (run / 'manifest.json').exists():
            continue
        for group in collect(run, run, quality):
            mode = 'thinking' if group['thinking'] else 'nonthinking'
            other_mode = 'nonthinking' if group['thinking'] else 'thinking'
            explicit = run in transfers.values()
            if explicit or (run.name == f'{other_mode}-draft' and group['method'] == 'ocyroe'):
                if explicit and (transfers.get(mode) != run or group['method'] != 'ocyroe'):
                    raise ValueError(f'Mode-transfer run must use ocyroe in the requested inference mode: {run}')
                if not explicit and mode in transfers:
                    continue
                if group['dataset'] == 'MATH-500' and target_size(group) == '4B':
                    add_unique(out['mode_transfer'], mode, group, f'mode_transfer[{mode}]')
                continue
            add_model(out['models'], group, strict=True)
            if (target_size(group) == '4B' and group['thinking']
                    and group['dataset'] == 'MATH-500' and group['method'] in component_keys):
                key = component_keys[group['method']]
                add_unique(out['component_ablation'], key, with_rounds(group, run), f'component_ablation[{key}]')
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--results', type=Path, nargs='+', action='extend',
                        help='Scan run directories at temperature 1.0 beneath these directories')
    source.add_argument('--archive', type=Path, help='Ordered archived benchmark configuration')
    parser.add_argument('--root', type=Path, nargs='+', action='extend', help='Archive roots, searched in order')
    parser.add_argument('--quality-dir', type=Path, nargs='+', action='extend', default=[])
    parser.add_argument('--mode-transfer-thinking', type=Path,
                        help='Non-thinking draft evaluated in thinking mode (scan mode only)')
    parser.add_argument('--mode-transfer-nonthinking', type=Path,
                        help='Thinking draft evaluated in non-thinking mode (scan mode only)')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.archive:
        if not args.root or args.quality_dir:
            parser.error('--archive requires --root and uses quality_dirs from its configuration')
        if args.mode_transfer_thinking or args.mode_transfer_nonthinking:
            parser.error('--mode-transfer-thinking and --mode-transfer-nonthinking require --results')
        out = collect_archive(args.root, tomllib.loads(args.archive.read_text()))
    else:
        if args.root:
            parser.error('--root requires --archive')
        out = collect_scan(args.results, args.quality_dir, args.mode_transfer_thinking, args.mode_transfer_nonthinking)
    write_json(args.output, out)


if __name__ == '__main__':
    main()
