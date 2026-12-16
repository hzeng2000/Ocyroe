"""Summarize the Qwen3-4B training ablation (Table 2b).

Reads draft validation histories from training directories and MATH-500 results from
evaluate.py outputs:

    python ae/scripts/summarize_training_ablation.py \
        --base-run <main 4B training directory> \
        --onehot-run <one-hot, decaying-lambda run> --onehot-eval <its MATH-500 evaluation> \
        --soft-run <soft, fixed-lambda run> --soft-eval <its MATH-500 evaluation> \
        --output results/paper-data/training-ablation.json

The step-0 row is the initial Domino draft; the converged row is the best checkpoint of the
main training run. Validation uses the same trajectories and anchors in every run.
"""

import argparse
import json
from pathlib import Path

from common import history, write_json


def math500(run):
    group = next(g for g in json.loads((run / 'summary.json').read_text())['groups'] if g['dataset'] == 'MATH-500')
    return dict(math_completed=group['completed'], math_tau=group['accepted_length'], math_tps=group['decode_tps'],
                math_e2e_s=group['e2e_s'], math_ttft_ms=group['ttft_ms'], math_repetitions=group['repetitions'],
                math_truncated=group['truncated'])


def ablation(run, evaluation, supervision, auxiliary_schedule):
    rows, best = history(run)
    return dict(supervision=supervision, auxiliary_schedule=auxiliary_schedule,
                source=str(run), best_step=best['step'], val_kl=best['kl'],
                val_adv=best['native_tree_reference_advance'],
                val_history=[dict(step=r['step'], kl=r['kl'], adv=r['native_tree_reference_advance']) for r in rows],
                **math500(evaluation))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ('base-run', 'onehot-run', 'onehot-eval', 'soft-run', 'soft-eval'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows, best = history(args.base_run)
    initial = next(r for r in rows if r['step'] == 0)
    out = dict(
        initial=dict(val_kl=initial['kl'], val_adv=initial['native_tree_reference_advance']),
        onehot_decay_1ep=ablation(args.onehot_run, args.onehot_eval, 'onehot', 'linear_decay'),
        soft_fixed_1ep=ablation(args.soft_run, args.soft_eval, 'soft', 'fixed'),
        converged=dict(source=str(args.base_run / 'draft/validation.jsonl'), best_step=best['step'],
                       val_kl=best['kl'], val_adv=best['native_tree_reference_advance'], roots=best['roots']))
    write_json(args.output, out)


if __name__ == '__main__':
    main()
