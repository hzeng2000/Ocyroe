"""Generate Table 6: nonthinking."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import (
    METHOD_ORDER_FULL,
    fmt_main_block,
    wide_12col_header,
    write_tex,
)


def gen_nonthinking_results(results: dict) -> str:
    nt_header = wide_12col_header(
        r"Decoding speedup over AR and accepted length $\tau$ for Qwen3-4B in non-thinking mode ($T=1.0$). AR reports decode throughput (tok/s); bold marks the best value per column.",
        "tab:main-nonthinking",
        env="table",
        placement="H",
        arraystretch="1.03",
        colspec=r"@{}l*{10}{ST}>{\hspace{3.5pt}}rrST@{}",
    )
    nt_body = fmt_main_block(results["models"]["4B"]["nonthinking"], METHOD_ORDER_FULL, r"\textbf{Qwen3-4B (Non-thinking)}")
    return "\n".join(nt_header + nt_body + [r"\bottomrule", r"\end{tabularx}", r"\end{table}"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmarks", type=Path, required=True, help="Benchmark summary JSON file")
    parser.add_argument("--output", type=Path, required=True, help="Output LaTeX file")
    args = parser.parse_args()
    results = json.loads(args.benchmarks.read_text(encoding="utf-8"))
    write_tex(args.output, gen_nonthinking_results(results))


if __name__ == "__main__":
    main()
