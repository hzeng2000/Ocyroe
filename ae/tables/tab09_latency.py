"""Generate Table 9: latency."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import (
    METHOD_DISPLAY,
    METHOD_ORDER_FULL,
    METHOD_ORDER_14B,
    write_tex,
)


def gen_latency_results(results: dict) -> str:
    lat_lines = [
        r"\begin{table}[H]",
        r"\caption{Mean time-to-first-token (TTFT), request end-to-end latency (E2E), accepted length $\tau$, and output usability (repetitions and truncations across all 500 prompts) on MATH-500 in thinking mode ($T=1.0$).}",
        r"\label{tab:latency}",
        r"\centering",
        r"\fontsize{7.4}{8.5}\selectfont",
        r"\setlength{\tabcolsep}{8pt}",
        r"\renewcommand{\arraystretch}{1.02}",
        r"\begin{tabular}{ll*{5}{r}}",
        r"\toprule",
        r"Target & Method & TTFT (ms) & Mean E2E (s) & Accepted length $\tau$ & Repeated & Truncated \\",
    ]
    for size, morder in [("4B", METHOD_ORDER_FULL), ("8B", METHOD_ORDER_FULL), ("14B", METHOD_ORDER_14B)]:
        methods = results["models"][size]["thinking"]
        lat_lines.append(r"\midrule")
        present = [m for m in morder if m in methods]
        for idx, m in enumerate(present):
            c = methods[m]["MATH-500"]
            if c['completed'] == 0:
                raise ValueError(f'No completed MATH-500 requests for Qwen3-{size} / {m}')
            tcol = f"Qwen3-{size}" if idx == 0 else ""
            tau_s = "1.00" if m == "ar" else f"{c['accepted_length']:.2f}"
            e2e_s = f"{c['e2e_s']/c['completed']:.2f}"
            if m == "ocyroe":
                lat_lines.append(r"\rowcolor{ocyroerow}")
                e2e_s = rf"\textbf{{{e2e_s}}}"
                tau_s = rf"\textbf{{{tau_s}}}"
            lat_lines.append(f"{tcol} & {METHOD_DISPLAY[m]} & {c['ttft_ms']:.2f} & {e2e_s} & {tau_s} & {c['repetitions']} & {c['truncated']} \\\\")
    lat_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lat_lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmarks", type=Path, required=True, help="Benchmark summary JSON file")
    parser.add_argument("--output", type=Path, required=True, help="Output LaTeX file")
    args = parser.parse_args()
    results = json.loads(args.benchmarks.read_text(encoding="utf-8"))
    write_tex(args.output, gen_latency_results(results))


if __name__ == "__main__":
    main()
