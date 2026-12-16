"""Generate Table 8: quality."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import (
    METHOD_DISPLAY,
    METHOD_ORDER_FULL,
    METHOD_ORDER_14B,
    QUALITY_5,
    require_quality,
    write_tex,
)


def gen_quality_results(results: dict) -> str:
    q_lines = [
        r"\begin{table}[H]",
        r"\caption{Task correctness (number of solved problems with one sampled completion per prompt, $T=1.0$). All speculative methods are distribution-preserving; small differences reflect sampling variance.}",
        r"\label{tab:quality}",
        r"\centering",
        r"\fontsize{7.4}{8.5}\selectfont",
        r"\setlength{\tabcolsep}{7.5pt}",
        r"\renewcommand{\arraystretch}{1.02}",
        r"\begin{tabular}{lll*{5}{r}}",
        r"\toprule",
        "Target & Mode & Method & " + " & ".join(lbl for _, lbl in QUALITY_5) + r" \\",
    ]
    for size, mode, mlbl, morder in [
        ("4B", "thinking", "Thinking", METHOD_ORDER_FULL),
        ("8B", "thinking", "Thinking", METHOD_ORDER_FULL),
        ("14B", "thinking", "Thinking", METHOD_ORDER_14B),
        ("4B", "nonthinking", "Non-thinking", METHOD_ORDER_FULL),
    ]:
        methods = results["models"][size][mode]
        q_lines.append(r"\midrule")
        present = [m for m in morder if m in methods]
        for idx, m in enumerate(present):
            tcol = f"Qwen3-{size}" if idx == 0 else ""
            mcol = mlbl if idx == 0 else ""
            vals = []
            for bk, _ in QUALITY_5:
                require_quality(methods[m][bk])
                vals.append(str(methods[m][bk]["correct"]))
            if m == "ocyroe":
                q_lines.append(r"\rowcolor{ocyroerow}")
            q_lines.append(f"{tcol} & {mcol} & {METHOD_DISPLAY[m]} & " + " & ".join(vals) + r" \\")
    q_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(q_lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmarks", type=Path, required=True, help="Benchmark summary JSON file")
    parser.add_argument("--output", type=Path, required=True, help="Output LaTeX file")
    args = parser.parse_args()
    results = json.loads(args.benchmarks.read_text(encoding="utf-8"))
    write_tex(args.output, gen_quality_results(results))


if __name__ == "__main__":
    main()
