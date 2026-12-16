"""Generate Table 3: latency summary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import (
    METHOD_DISPLAY,
    require_quality,
    write_tex,
)


def gen_latency_summary(results: dict) -> str:
    lines = [
        r"\begin{table}[!ht]",
        r"\caption{Mean TTFT, end-to-end request latency (E2E), and solved problems (/500) on MATH-500 (thinking, $T=1.0$).}",
        r"\label{tab:latency-summary}",
        r"\centering",
        r"\fontsize{7.7}{9.0}\selectfont",
        r"\setlength{\tabcolsep}{4pt}",
        r"\renewcommand{\arraystretch}{1.03}",
        r"\begin{tabularx}{\columnwidth}{@{}lLrrr@{}}",
        r"\toprule",
        r"Target & Method & TTFT (ms) & E2E (s) & Solved \\",
    ]
    for size in ("4B", "8B", "14B"):
        methods = results["models"][size]["thinking"]
        lines.append(r"\midrule")
        for idx, m in enumerate(("ar", "dspark", "ocyroe")):
            c = methods[m]["MATH-500"]
            require_quality(c)
            tcol = f"Qwen3-{size}" if idx == 0 else ""
            e2e = f"{c['e2e_s']/c['completed']:.2f}"
            if m == "ocyroe":
                lines.append(r"\rowcolor{ocyroerow}")
                e2e = rf"\textbf{{{e2e}}}"
            lines.append(f"{tcol} & {METHOD_DISPLAY[m]} & {c['ttft_ms']:.1f} & {e2e} & {c['correct']} \\\\")
    lines += [
        r"\bottomrule",
        r"\end{tabularx}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmarks", type=Path, required=True, help="Benchmark summary JSON file")
    parser.add_argument("--output", type=Path, required=True, help="Output LaTeX file")
    args = parser.parse_args()
    results = json.loads(args.benchmarks.read_text(encoding="utf-8"))
    write_tex(args.output, gen_latency_summary(results))


if __name__ == "__main__":
    main()
