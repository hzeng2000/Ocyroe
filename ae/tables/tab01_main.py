"""Generate Table 1: main."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import (
    METHOD_ORDER_FULL,
    METHOD_ORDER_14B,
    fmt_main_block,
    wide_12col_header,
    write_tex,
)


def gen_main_results(results: dict) -> str:
    header = wide_12col_header(
        r"Speedup over autoregressive decoding (AR) and mean accepted length $\tau$ in thinking mode. AR rows report absolute decode throughput (tok/s); bold marks the best value per column. GPQA: GPQA-Diamond; LCB: LiveCodeBench-v6; SWE: SWE-bench Verified.",
        "tab:main",
        placement="t",
        arraystretch="1.05",
    )
    body = []
    body += fmt_main_block(results["models"]["4B"]["thinking"], METHOD_ORDER_FULL, r"\textbf{Qwen3-4B}")
    body += fmt_main_block(results["models"]["8B"]["thinking"], METHOD_ORDER_FULL, r"\textbf{Qwen3-8B}")
    body += fmt_main_block(results["models"]["14B"]["thinking"], METHOD_ORDER_14B, r"\textbf{Qwen3-14B}")
    return "\n".join(header + body + [r"\bottomrule", r"\end{tabularx}", r"\end{table*}"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmarks", type=Path, required=True, help="Benchmark summary JSON file")
    parser.add_argument("--output", type=Path, required=True, help="Output LaTeX file")
    args = parser.parse_args()
    results = json.loads(args.benchmarks.read_text(encoding="utf-8"))
    write_tex(args.output, gen_main_results(results))


if __name__ == "__main__":
    main()
