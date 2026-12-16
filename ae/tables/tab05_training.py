"""Generate Table 5: training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import write_tex


def gen_training_results(training: dict) -> str:
    if not training["runs"]:
        raise ValueError("No training runs available; summarize completed training runs first")
    tree_budget = training["runs"][0]["tree_budget"]
    return "\n".join(
        [
            r"\begin{table}[H]",
            rf"\caption{{Training corpora, selected checkpoints, and validation {tree_budget}-node reference path advance.}}",
            r"\label{tab:training}",
            r"\centering",
            r"\fontsize{7.5}{8.8}\selectfont",
            r"\setlength{\tabcolsep}{5.5pt}",
            r"\renewcommand{\arraystretch}{1.03}",
            r"\begin{tabular}{llrrccr}",
            r"\toprule",
            rf"Target model & Mode & Train trajectories & Val.\ trajectories & Block / Tree budget & Selected step & Val.\ {tree_budget}-node advance \\",
            r"\midrule",
            *[
                f"{run['target']} & {run['mode']} & {run['train_trajectories']:,} & "
                f"{run['val_trajectories']:,} & {run['block_size']} / {run['tree_budget']} nodes & "
                f"{run['best_step']:,} & {run['val_advance']:.3f}" + r" \\"
                for run in training["runs"]
            ],
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True, help="Training summary JSON file")
    parser.add_argument("--output", type=Path, required=True, help="Output LaTeX file")
    args = parser.parse_args()
    training = json.loads(args.training.read_text(encoding="utf-8"))
    write_tex(args.output, gen_training_results(training))


if __name__ == "__main__":
    main()
