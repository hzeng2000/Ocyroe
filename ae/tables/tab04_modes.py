"""Generate Table 4: modes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import require_quality, write_tex


def gen_mode_results(results: dict) -> str:
    th_ar = results["models"]["4B"]["thinking"]["ar"]["MATH-500"]["decode_tps"]
    nt_ar = results["models"]["4B"]["nonthinking"]["ar"]["MATH-500"]["decode_tps"]
    th_th = results["models"]["4B"]["thinking"]["ocyroe"]["MATH-500"]
    nt_nt = results["models"]["4B"]["nonthinking"]["ocyroe"]["MATH-500"]
    th_nt = results["mode_transfer"]["thinking"]
    nt_th = results["mode_transfer"]["nonthinking"]
    for group in (th_th, nt_nt, th_nt, nt_th):
        require_quality(group)
    if th_ar <= 0 or nt_ar <= 0:
        raise ValueError("AR decode throughput must be positive in both inference modes")

    return "\n".join(
        [
            r"\begin{table}[!ht]",
            r"\caption{Thinking and non-thinking drafts evaluated in both inference modes on Qwen3-4B MATH-500. Cells report speedup over AR in each mode, $\tau$, and solved problems out of 500.}",
            r"\label{tab:modes}",
            r"\centering",
            r"\fontsize{7.8}{9.4}\selectfont",
            r"\setlength{\tabcolsep}{4pt}",
            r"\renewcommand{\arraystretch}{1.10}",
            r"\begin{tabularx}{\columnwidth}{@{}Lcc@{}}",
            r"\toprule",
            r"Inference mode & Thinking draft & Non-thinking draft \\",
            r"\midrule",
            rf"Thinking & \textbf{{{th_th['decode_tps']/th_ar:.2f}$\times$}} (\textbf{{{th_th['accepted_length']:.2f}}}, {th_th['correct']}) & {th_nt['decode_tps']/th_ar:.2f}$\times$ ({th_nt['accepted_length']:.2f}, {th_nt['correct']}) \\",
            rf"Non-thinking & {nt_th['decode_tps']/nt_ar:.2f}$\times$ ({nt_th['accepted_length']:.2f}, {nt_th['correct']}) & \textbf{{{nt_nt['decode_tps']/nt_ar:.2f}$\times$}} (\textbf{{{nt_nt['accepted_length']:.2f}}}, {nt_nt['correct']}) \\",
            r"\bottomrule",
            r"\end{tabularx}",
            r"\end{table}",
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmarks", type=Path, required=True, help="Benchmark summary JSON file")
    parser.add_argument("--output", type=Path, required=True, help="Output LaTeX file")
    args = parser.parse_args()
    results = json.loads(args.benchmarks.read_text(encoding="utf-8"))
    write_tex(args.output, gen_mode_results(results))


if __name__ == "__main__":
    main()
