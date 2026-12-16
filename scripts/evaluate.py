"""Evaluate a method on complete datasets or SWE-bench histories."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import signal
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from common.config import ROOT, load_config, method_config
from common.generation import GenerationAborted, aborted, flush, generate, input_hash
from common.serving import command, serving
from common.workloads import EvaluationInputs
from ocyroe.io import digest, write_json
from report import report


def run(config, inputs, output, gpus):
    output = Path(output)
    (output / 'complete.json').unlink(missing_ok=True)
    try:
        run_requests(config, inputs, output, gpus)
    except GenerationAborted as error:
        record = error.record
        if 'dataset' in record:
            path = output / 'requests' / (hashlib.sha256(record['id'].encode()).hexdigest() + '.json')
            write_json(path, record)
        else:
            with (output / 'failed_requests.jsonl').open('a') as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + '\n')
        report([output], output)
        raise


def run_requests(config, inputs, output, gpus):
    output = Path(output)
    raw = output / 'requests'
    raw.mkdir(parents=True, exist_ok=True)
    method = config['method']
    with serving(config, output, gpus) as client:
        # Warm the model before timing; the warmup has its own record.
        first_row = next(iter(next(iter(inputs.groups.values()))))
        warm_ids = inputs.token_ids(first_row)
        if len(warm_ids) + config['workload']['context_reserve'] < config['server']['context_length']:
            warm = generate(client, warm_ids, dict(id='warmup'), method, config, max_new_tokens=32)
            write_json(output / 'warmup.json', warm)
        for suite, rows in inputs.groups.items():
            episode = None
            previous_ids = None
            restore_cache = False
            for seed in rows:
                current = seed.get('episode', seed['id'])
                if current != episode:
                    flush(client)
                    episode, previous_ids, restore_cache = current, None, False
                messages = inputs.messages(seed) if suite == 'prompts' else None
                turns = range(len(seed['turns'])) if suite == 'prompts' else [seed['turn']]
                followup_exclusion = None
                for turn in turns:
                    ident = f"{seed['id']}:turn{turn + 1}" if suite == 'prompts' else seed['id']
                    path = raw / (hashlib.sha256(ident.encode()).hexdigest() + '.json')
                    ids = inputs.token_ids(seed, messages) if followup_exclusion is None else []
                    result = json.loads(path.read_text()) if path.exists() else None
                    if result is not None and (aborted(result) or (
                            suite == 'prompts' and turn > 0 and result['input_sha256'] != input_hash(ids))):
                        with (output / 'replaced_requests.jsonl').open('a') as stream:
                            stream.write(json.dumps(result, ensure_ascii=False) + '\n')
                        path.unlink()
                        result = None
                    if result is not None:
                        if not result.get('excluded'):
                            restore_cache = suite == 'sessions'
                    else:
                        row = dict(id=ident, suite=suite, dataset=seed['dataset'], episode=episode,
                                   turn=turn, first_in_session=turn == 0)
                        if (followup_exclusion or len(ids) + config['workload']['context_reserve']
                                >= config['server']['context_length']):
                            result = dict(**row, mode=method, excluded=followup_exclusion or 'context_capacity',
                                          prompt_tokens=len(ids), input_sha256=input_hash(ids))
                        else:
                            if restore_cache and previous_ids is not None:
                                primed = generate(client, previous_ids, dict(id='cache-restore'), method,
                                                  config, max_new_tokens=1)
                                with (output / 'cache_restore.jsonl').open('a') as stream:
                                    stream.write(json.dumps(dict(next_id=ident, prompt_tokens=len(previous_ids),
                                        seconds=primed['e2e_s'])) + '\n')
                                restore_cache = False
                            local = copy.deepcopy(config)
                            local['workload']['seed'] = seed.get('generation_seed', config['workload']['seed'])
                            result = generate(client, ids, row, method, local)
                        write_json(path, result)
                        print(f"{method}: {ident} output_tokens={result.get('completion_tokens', 0)}", flush=True)
                    if not result.get('excluded'):
                        previous_ids = ids
                    if suite == 'prompts' and turn + 1 < len(seed['turns']):
                        text = result.get('response', {}).get('text', '')
                        if result.get('excluded'):
                            followup_exclusion = 'previous_turn_excluded'
                            continue
                        if config['workload']['thinking']:
                            if '</think>' not in text:
                                followup_exclusion = 'previous_turn_unclosed_thinking'
                                continue
                            text = text.rsplit('</think>', 1)[-1]
                        answer = text.strip()
                        messages += [dict(role='assistant', content=answer),
                                     dict(role='user', content=seed['turns'][turn + 1])]
    report([output], output)
    write_json(output / 'complete.json', dict(completed=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--method', required=True, help='Method key from the model configuration, e.g. ar, ocyroe, dspark')
    parser.add_argument('--draft', type=Path, help='Draft checkpoint; required for ocyroe and draft_training')
    parser.add_argument('--data', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpus', required=True, help='Explicit physical GPU IDs, e.g. 4 or 0,1,2,3,4,5,6,7')
    parser.add_argument('--thinking', action=argparse.BooleanOptionalAction, required=True)
    parser.add_argument('--temperature', type=float, required=True)
    parser.add_argument('--prefix-verification', action='store_true',
                        help='Use shared-prefix/tree-suffix attention for tree verification')
    parser.add_argument('--dry-run', action='store_true', help='Render inputs and launch configuration without starting a model')
    args = parser.parse_args()
    if args.method in ('ocyroe', 'draft_training') and args.draft is None:
        parser.error(f'--draft is required for --method {args.method}')
    config = method_config(load_config(args.config), args.method, draft=args.draft)
    if args.prefix_verification:
        if config.get('runtime', {}).get('module') == 'ocyroe.runtime.server':
            parser.error('This method already uses prefix verification')
        if config['server'].get('speculative_algorithm') not in ('EAGLE3', 'DDTREE', 'DOMINOTREE'):
            parser.error('--prefix-verification requires EAGLE3, DDTREE or DOMINOTREE tree verification')
        config.setdefault('runtime', {})['module'] = 'ocyroe.runtime.server'
        config['method'] += '_prefix'
    config['workload'].update(thinking=args.thinking, temperature=args.temperature)
    inputs = EvaluationInputs(config, [p.resolve() for p in args.data])
    if len(inputs.groups) != 1:
        parser.error('Run independent prompts and agent replay separately to preserve their cache policies')
    suite = next(iter(inputs.groups))
    config['server']['disable_radix_cache'] = suite == 'prompts'
    manifest = dict(config=config, physical_gpus=args.gpus, input_hashes=inputs.source_hashes(),
        encoding=inputs.encoding_manifest(), source_code={str(p.relative_to(ROOT)): digest(p)
            for directory in (ROOT/'src/ocyroe', ROOT/'scripts')
            for p in sorted(directory.rglob('*.py'))},
        expected_requests=sum(len(r['turns']) if suite == 'prompts' else 1
            for suite, rows in inputs.groups.items() for r in rows))
    if args.dry_run:
        print(json.dumps(dict(command=command(config), **manifest), indent=2))
        return
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output/'manifest.json'
    if path.exists():
        previous = json.loads(path.read_text())
        if any(previous[key] != manifest[key] for key in ('config', 'input_hashes', 'encoding')):
            raise ValueError('Run configuration, inputs or encoding changed; choose a new output directory')
    else:
        write_json(path, manifest)
    run(config, inputs, args.output, args.gpus)


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    main()
