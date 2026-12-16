"""Generate Table 10: swe."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import (
    METHOD_DISPLAY,
    METHOD_ORDER_FULL,
    write_tex,
)


def gen_swe_results(results: dict) -> str:
    ctx = results["methods"]
    counts = [group["requests"] for group in ctx["ar"]["groups"]]
    swe_lines = [
        r"\begin{table}[H]",
        r"\caption{SWE-bench replay decode throughput (tok/s), accepted length $\tau$, and mean speculative round time (ms) grouped by input context length on Qwen3-4B (thinking, $T=1.0$). Prefix cache is enabled within each episode history and cleared between episodes.}",
        r"\label{tab:swe}",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{6pt}",
        r"\renewcommand{\arraystretch}{1.06}",
        r"\begin{tabular}{lrrr@{\hspace{14pt}}rrr@{\hspace{14pt}}rrr}",
        r"\toprule",
        rf"Method & \multicolumn{{3}}{{c}}{{$<16$K ({counts[0]:,} reqs)}} & \multicolumn{{3}}{{c}}{{16K--32K ({counts[1]:,} reqs)}} & \multicolumn{{3}}{{c}}{{32K--40K ({counts[2]:,} reqs)}} \\",
        r"\cmidrule(l{4pt}r{12pt}){2-4}\cmidrule(l{4pt}r{12pt}){5-7}\cmidrule(l{4pt}r{4pt}){8-10}",
        r" & Tok/s & $\tau$ & ms/rd & Tok/s & $\tau$ & ms/rd & Tok/s & $\tau$ & ms/rd \\",
        r"\midrule",
    ]
    for m in METHOD_ORDER_FULL:
        if m not in ctx:
            continue
        gs = ctx[m]["groups"]
        cells = []
        for g in gs:
            tps = f"{g['decode_tps']:.1f}" if g['decode_tps'] > 0 else "---"
            tau = "1.00" if m == "ar" else (f"{g['accepted_length']:.2f}" if g['accepted_length'] is not None else "---")
            if g['decode_tps'] <= 0:
                rms = "---"
            elif m == "ar":
                rms = f"{1000.0 / g['decode_tps']:.2f}"
            elif g["round_ms"] is not None:
                rms = f"{g['round_ms']:.2f}"
            else:
                rms = "---"
            if m == "ocyroe":
                if tps != "---":
                    tps = rf"\textbf{{{tps}}}"
                if tau != "---":
                    tau = rf"\textbf{{{tau}}}"
            cells += [tps, tau, rms]
        if m == "ocyroe":
            swe_lines.append(r"\rowcolor{ocyroerow}")
        swe_lines.append(METHOD_DISPLAY[m] + " & " + " & ".join(cells) + r" \\")
    swe_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(swe_lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--swe-context", type=Path, required=True, help="SWE context summary JSON file")
    parser.add_argument("--output", type=Path, required=True, help="Output LaTeX file")
    args = parser.parse_args()
    results = json.loads(args.swe_context.read_text(encoding="utf-8"))
    write_tex(args.output, gen_swe_results(results))


if __name__ == "__main__":
    main()
