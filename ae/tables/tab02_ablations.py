"""Generate Table 2: ablations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import write_tex


def gen_ablation_results(results: dict, train_abl: dict) -> str:
    ca = results["component_ablation"]
    b_full, b_tr, b_vr, b_base = ca["full"], ca["draft_training"], ca["prefix_verification"], ca["baseline"]

    onehot = train_abl["onehot_decay_1ep"]
    soft = train_abl["soft_fixed_1ep"]
    tr_rows = [
        f"Domino (step 0) & {train_abl['initial']['val_kl']:.3f} & {train_abl['initial']['val_adv']:.2f} & {b_vr['accepted_length']:.2f} & {b_vr['decode_tps']:.1f} \\\\",
        f"One-hot, annealed $\\lambda$ (1 ep) & {onehot['val_kl']:.3f} & {onehot['val_adv']:.2f} & {onehot['math_tau']:.2f} & {onehot['math_tps']:.1f} \\\\",
        f"Soft KD, fixed $\\lambda$ (1 ep) & {soft['val_kl']:.3f} & {soft['val_adv']:.2f} & {soft['math_tau']:.2f} & {soft['math_tps']:.1f} \\\\",
        rf"\rowcolor{{ocyroerow}} Soft KD, fixed $\lambda$ (\method{{}}) & \textbf{{{train_abl['converged']['val_kl']:.3f}}} & \textbf{{{train_abl['converged']['val_adv']:.2f}}} & \textbf{{{b_full['accepted_length']:.2f}}} & \textbf{{{b_full['decode_tps']:.1f}}} \\",
    ]

    return "\n".join(
        [
            r"\begin{table*}[t]",
            r"\caption{Ablations on Qwen3-4B MATH-500. \textbf{(a)} Removing draft distillation, decomposed verification, or both (which recovers DominoTree). \textbf{(b)} Training data and objective, all evaluated with decomposed verification; ``1 ep'' denotes one training epoch.}",
            r"\label{tab:ablation}",
            r"\centering",
            r"\fontsize{7.6}{9.2}\selectfont",
            r"\renewcommand{\arraystretch}{1.08}",
            r"\begin{minipage}[t]{0.486\textwidth}",
            r"\centering",
            r"\setlength{\tabcolsep}{4.8pt}",
            r"\textbf{(a) Component ablation}\\[2.5pt]",
            r"\begin{tabularx}{\linewidth}{@{}Lrrr@{}}",
            r"\toprule",
            r"Configuration & $\tau$ & Rd (ms) & Tok/s \\",
            r"\midrule",
            rf"\rowcolor{{ocyroerow}} \method{{}} & {b_full['accepted_length']:.2f} & {b_full['round_ms']:.2f} & \textbf{{{b_full['decode_tps']:.1f}}} \\",
            f"w/o draft distillation & {b_vr['accepted_length']:.2f} & {b_vr['round_ms']:.2f} & {b_vr['decode_tps']:.1f} \\\\",
            f"w/o decomposed verification & {b_tr['accepted_length']:.2f} & {b_tr['round_ms']:.2f} & {b_tr['decode_tps']:.1f} \\\\",
            f"w/o both (DominoTree) & {b_base['accepted_length']:.2f} & {b_base['round_ms']:.2f} & {b_base['decode_tps']:.1f} \\\\",
            r"\bottomrule",
            r"\end{tabularx}",
            r"\end{minipage}\hfill",
            r"\begin{minipage}[t]{0.486\textwidth}",
            r"\centering",
            r"\setlength{\tabcolsep}{4.0pt}",
            r"\textbf{(b) Training ablation}\\[2.5pt]",
            r"\begin{tabularx}{\linewidth}{@{}Lrrrr@{}}",
            r"\toprule",
            r"Training setup & Val.\,KL & Val.\,adv. & $\tau$ & Tok/s \\",
            r"\midrule",
            *tr_rows,
            r"\bottomrule",
            r"\end{tabularx}",
            r"\end{minipage}",
            r"\end{table*}",
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmarks", type=Path, required=True, help="Benchmark summary JSON file")
    parser.add_argument("--training-ablation", type=Path, required=True, help="Training ablation JSON file")
    parser.add_argument("--output", type=Path, required=True, help="Output LaTeX file")
    args = parser.parse_args()
    results = json.loads(args.benchmarks.read_text(encoding="utf-8"))
    training = json.loads(args.training_ablation.read_text(encoding="utf-8"))
    write_tex(args.output, gen_ablation_results(results, training))


if __name__ == "__main__":
    main()
