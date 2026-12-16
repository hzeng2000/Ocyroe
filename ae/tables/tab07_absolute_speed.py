"""Generate Table 7: absolute speed."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import (
    fmt_throughput_blocks,
    BENCHMARKS_12,
    write_tex,
)


def gen_absolute_results(results: dict) -> str:
    abs_lines = [
        r"\begin{table}[H]",
        r"\caption{Absolute decode throughput (tok/s) in thinking mode ($T=1.0$) corresponding to \cref{tab:main}; bold marks the best value per column. GPQA: GPQA-Diamond; LCB: LiveCodeBench-v6; SWE: SWE-bench Verified.}",
        r"\label{tab:absolute-speed}",
        r"\centering",
        r"\fontsize{7.6}{8.8}\selectfont",
        r"\setlength{\tabcolsep}{2pt}",
        r"\renewcommand{\arraystretch}{1.04}",
        r"\begin{tabularx}{\textwidth}{@{}l>{\hsize=1.22\hsize\raggedleft\arraybackslash}X*{11}{>{\hsize=0.98\hsize\raggedleft\arraybackslash}X}@{}}",
        r"\toprule",
        r"\multirow{2}{*}[-2pt]{Method} & \multirow{2}{*}[-2pt]{MATH-500} & \multirow{2}{*}[-2pt]{AIME 24} & \multirow{2}{*}[-2pt]{AIME 25} & \multirow{2}{*}[-2pt]{GPQA} & \multirow{2}{*}[-2pt]{LCB} & \multirow{2}{*}[-2pt]{SWE} & \multicolumn{6}{c}{Spec-Bench} \\",
        r"\cmidrule(l{4pt}r{0pt}){8-13}",
        r" & & & & & & & MT-B. & Trans. & Sum. & QA & Math & RAG \\",
    ]
    abs_lines += fmt_throughput_blocks(results, BENCHMARKS_12)
    abs_lines += [r"\bottomrule", r"\end{tabularx}", r"\end{table}"]
    return "\n".join(abs_lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmarks", type=Path, required=True, help="Benchmark summary JSON file")
    parser.add_argument("--output", type=Path, required=True, help="Output LaTeX file")
    args = parser.parse_args()
    results = json.loads(args.benchmarks.read_text(encoding="utf-8"))
    write_tex(args.output, gen_absolute_results(results))


if __name__ == "__main__":
    main()
