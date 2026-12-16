"""Generate Table 11: concurrency."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import write_tex


def gen_concurrency_results(concurrency: dict) -> str:
    conc = concurrency["results"]
    cs = ("1", "2", "4", "8")
    c_lines = [
        r"\begin{table}[H]",
        r"\caption{Steady-state system throughput (tok/s) and accepted length $\tau$ under closed-loop concurrent serving on MATH-500 (Qwen3-4B, thinking, $T=1.0$). Each cell keeps $C$ requests in flight for a 300-second window after a 20-second warmup; the server never queues requests. Both \method{} rows use one draft checkpoint with different tree budgets.}",
        r"\label{tab:concurrency-steady}",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{6.5pt}",
        r"\renewcommand{\arraystretch}{1.06}",
        r"\begin{tabular}{lrrrr@{\hspace{16pt}}rrrr}",
        r"\toprule",
        r"Method & \multicolumn{4}{c}{Steady-state throughput (tok/s)} & \multicolumn{4}{c}{Accepted length $\tau$} \\",
        r"\cmidrule(l{4pt}r{14pt}){2-5}\cmidrule(l{4pt}r{4pt}){6-9}",
        r" & $C=1$ & $C=2$ & $C=4$ & $C=8$ & $C=1$ & $C=2$ & $C=4$ & $C=8$ \\",
        r"\midrule",
    ]
    rows = [("ar", "AR"), ("eagle3", "EAGLE-3"), ("dflash", "DFlash"), ("domino", "Domino"), ("dspark", "DSpark"),
            ("dominotree", "DominoTree"), ("ddtree", "DDTree"),
            ("ocyroe", r"\method{} (32-node tree)"), ("ocyroe-b16", r"\method{} (16-node tree)")]
    best = {c: max(conc[m][c]["steady_tps"] for m, _ in rows) for c in cs}
    for m, name in rows:
        ss = []
        for c in cs:
            v = conc[m][c]["steady_tps"]
            cell = f"{v:,.0f}"
            ss.append(rf"\textbf{{{cell}}}" if round(v) >= round(best[c]) else cell)
        tt = [("1.00" if conc[m][c]["accepted_length"] is None else f"{conc[m][c]['accepted_length']:.2f}") for c in cs]
        if m.startswith("ocyroe"):
            c_lines.append(r"\rowcolor{ocyroerow}")
        c_lines.append(name + " & " + " & ".join(ss + tt) + r" \\")
    c_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(c_lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--concurrency", type=Path, required=True, help="Concurrency summary JSON file")
    parser.add_argument("--output", type=Path, required=True, help="Output LaTeX file")
    args = parser.parse_args()
    concurrency = json.loads(args.concurrency.read_text(encoding="utf-8"))
    write_tex(args.output, gen_concurrency_results(concurrency))


if __name__ == "__main__":
    main()
