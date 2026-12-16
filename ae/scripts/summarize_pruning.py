"""Summarize two-stage pruning from scripts/analyze_tree_coverage.py outputs (Figure 2b, §2.2, §4.3).

    python ae/scripts/summarize_pruning.py \
        --before results/tree-pruning/before \
        --after results/tree-pruning/after \
        --output results/paper-data/pruning.json

``--before`` analyzes the released Domino draft and ``--after`` the trained Ocyroe draft on the
same validation anchors. Token pruning counts target top-1 tokens at depths 2-16 that fall
outside the base head's shortlist; tree pruning bins candidate-pool nodes by target path
probability; expected acceptance is one plus the target probability mass of the retained tree.
"""

import argparse
import json
from pathlib import Path

from common import write_json

import numpy as np


def summarize(run):
    records = [json.loads(line) for line in (run / 'pruning.jsonl').read_text().splitlines()]
    tokens = [t for row in records for t in row['token_candidates'] if t['depth'] > 1]
    kept = np.array([t['retained'] for t in tokens], dtype=bool)
    target = np.array([t['target'] for t in tokens])
    paths = np.exp([p for row in records for p in row['tree']['target_logp']])
    retained = np.array([k for row in records for k in row['tree']['retained']], dtype=bool)
    edges = np.linspace(0, 1, 6)
    kept_nodes, _ = np.histogram(paths[retained], bins=edges)
    pruned_nodes, _ = np.histogram(paths[~retained], bins=edges)
    coverage = [json.loads(line) for line in (run / 'coverage.jsonl').read_text().splitlines()]
    mean = lambda key: float(np.mean([sum(r[key]) for r in coverage]))
    return dict(token_pruned_pct=float((~kept).mean() * 100) if kept.size else None,
                token_pruned_median_p=float(np.median(target[~kept])) if (~kept).any() else None,
                tree_pruned_pct=[100 * int(pruned) / int(total) if total else None
                                 for pruned, total in zip(pruned_nodes, kept_nodes + pruned_nodes)],
                tree_kept_counts=kept_nodes.tolist(), tree_pruned_counts=pruned_nodes.tolist(),
                draft_ref_adv=mean('draft_reference') + 1, target_ref_adv=mean('target_reference') + 1,
                pool_ref_adv=mean('pool_reference') + 1, draft_expected_accept=mean('draft') + 1,
                target_expected_accept=mean('target') + 1, pool_expected_accept=mean('pool') + 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--before', type=Path, required=True)
    parser.add_argument('--after', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, dict(before_domino=summarize(args.before), after_ocyroe=summarize(args.after)))


if __name__ == '__main__':
    main()
