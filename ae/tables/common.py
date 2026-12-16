"""Shared table constants, wide-table formatting, and LaTeX output."""

from __future__ import annotations

from pathlib import Path

METHOD_DISPLAY = {
    "ar": "AR",
    "eagle3": "EAGLE-3",
    "dflash": "DFlash",
    "domino": "Domino",
    "dominotree": "DominoTree",
    "ddtree": "DDTree",
    "dspark": "DSpark",
    "ocyroe": r"\method{}",
}

METHOD_ORDER_FULL = ["ar", "eagle3", "dflash", "domino", "dominotree", "ddtree", "dspark", "ocyroe"]

METHOD_ORDER_14B = ["ar", "eagle3", "dflash", "ddtree", "dspark", "ocyroe"]

BENCHMARKS_12 = [
    ("MATH-500", "MATH-500"),
    ("AIME-2024", "AIME 24"),
    ("AIME-2025", "AIME 25"),
    ("GPQA-Diamond", "GPQA"),
    ("LiveCodeBench-v6", "LCB"),
    ("SWE-bench-Verified/replay", "SWE"),
    ("Spec-Bench/mt-bench", "MT-B."),
    ("Spec-Bench/translation", "Trans."),
    ("Spec-Bench/summarization", "Sum."),
    ("Spec-Bench/qa", "QA"),
    ("Spec-Bench/math-reasoning", "Math"),
    ("Spec-Bench/rag", "RAG"),
]

QUALITY_5 = [
    ("MATH-500", "MATH-500 (/500)"),
    ("AIME-2024", "AIME 24 (/30)"),
    ("AIME-2025", "AIME 25 (/30)"),
    ("GPQA-Diamond", "GPQA (/198)"),
    ("LiveCodeBench-v6", "LCB (/1055)"),
]


def fmt_main_block(methods: dict, method_order: list[str], header_title: str) -> list[str]:
    speculative = [m for m in method_order if m != "ar" and m in methods]
    if not speculative:
        raise ValueError(f"No speculative methods available for {header_title}")
    ar = methods["ar"]
    best_sp: dict[str, float] = {}
    best_tau: dict[str, float] = {}
    for bkey, _ in BENCHMARKS_12:
        ar_tps = ar[bkey]["decode_tps"]
        if ar_tps <= 0:
            raise ValueError(f"AR decode throughput must be positive for {header_title}: {bkey}")
        sps = [methods[m][bkey]["decode_tps"] / ar_tps for m in speculative]
        taus = [methods[m][bkey]["accepted_length"] for m in speculative]
        best_sp[bkey] = max(round(x, 2) for x in sps)
        best_tau[bkey] = max(round(x, 2) for x in taus)

    lines = [
        r"\midrule",
        rf"\multicolumn{{25}}{{@{{}}c@{{}}}}{{{header_title}}} \\",
        r"\midrule",
    ]
    ar_cells = [rf"\multicolumn{{2}}{{c}}{{\hspace{{3pt}}{ar[bkey]['decode_tps']:.1f}}}" for bkey, _ in BENCHMARKS_12]
    lines.append("AR & " + " & ".join(ar_cells) + r" \\")
    for m in method_order:
        if m == "ar" or m not in methods:
            continue
        row = [METHOD_DISPLAY[m]]
        for bkey, _ in BENCHMARKS_12:
            ar_tps = ar[bkey]["decode_tps"]
            sp = methods[m][bkey]["decode_tps"] / ar_tps
            tau = methods[m][bkey]["accepted_length"]
            sp_s = f"{sp:.2f}"
            tau_s = f"{tau:.2f}"
            if round(sp, 2) >= best_sp[bkey]:
                sp_s = rf"\textbf{{{sp_s}}}"
            if round(tau, 2) >= best_tau[bkey]:
                tau_s = rf"\textbf{{{tau_s}}}"
            row.append(sp_s + r"$\times$")
            row.append(tau_s)
        if m == "ocyroe":
            lines.append(r"\rowcolor{ocyroerow}")
        lines.append(" & ".join(row) + r" \\")
    return lines


def fmt_throughput_blocks(results: dict, benchmarks: list[tuple[str, str]]) -> list[str]:
    """Absolute throughput rows grouped by target model."""
    lines = []
    for size, morder in [("4B", METHOD_ORDER_FULL), ("8B", METHOD_ORDER_FULL), ("14B", METHOD_ORDER_14B)]:
        methods = results["models"][size]["thinking"]
        speculative = [m for m in morder if m != "ar" and m in methods]
        if not speculative:
            raise ValueError(f"No speculative methods available for Qwen3-{size}")
        bests = {bk: max(round(methods[m][bk]["decode_tps"], 1) for m in speculative) for bk, _ in benchmarks}
        lines += [
            r"\midrule",
            rf"\multicolumn{{{len(benchmarks) + 1}}}{{@{{}}c@{{}}}}{{\textbf{{Qwen3-{size}}}}} \\",
            r"\midrule",
        ]
        for m in morder:
            if m not in methods:
                continue
            vals = []
            for bk, _ in benchmarks:
                v = methods[m][bk]["decode_tps"]
                s = f"{v:.1f}"
                if m != "ar" and round(v, 1) >= bests[bk]:
                    s = rf"\textbf{{{s}}}"
                vals.append(s)
            if m == "ocyroe":
                lines.append(r"\rowcolor{ocyroerow}")
            lines.append(METHOD_DISPLAY[m] + " & " + " & ".join(vals) + r" \\")
    return lines


def wide_12col_header(
    caption: str,
    label: str,
    env: str = "table*",
    placement: str = "t",
    arraystretch: str = "1.05",
    colspec: str = r"@{}l*{12}{ST}@{}",
) -> list[str]:
    return [
        rf"\begin{{{env}}}[{placement}]",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\centering",
        r"\fontsize{6.65}{7.85}\selectfont",
        r"\setlength{\tabcolsep}{0.75pt}",
        rf"\renewcommand{{\arraystretch}}{{{arraystretch}}}",
        rf"\begin{{tabularx}}{{\textwidth}}{{{colspec}}}",
        r"\toprule",
        r"\multirow{3}{*}[-4.5pt]{Method} & \multicolumn{2}{c}{\multirow{2}{*}[-2pt]{\hspace{3pt}MATH-500}} & \multicolumn{2}{c}{\multirow{2}{*}[-2pt]{\hspace{3pt}AIME 24}} & \multicolumn{2}{c}{\multirow{2}{*}[-2pt]{\hspace{3pt}AIME 25}} & \multicolumn{2}{c}{\multirow{2}{*}[-2pt]{\hspace{3pt}GPQA}} & \multicolumn{2}{c}{\multirow{2}{*}[-2pt]{\hspace{3pt}LCB}} & \multicolumn{2}{c}{\multirow{2}{*}[-2pt]{\hspace{3pt}SWE}} & \multicolumn{12}{c}{\hspace{3pt}Spec-Bench} \\",
        r"\cmidrule(l{4.5pt}r{0pt}){14-25}",
        r" & \multicolumn{2}{c}{} & \multicolumn{2}{c}{} & \multicolumn{2}{c}{} & \multicolumn{2}{c}{} & \multicolumn{2}{c}{} & \multicolumn{2}{c}{} & \multicolumn{2}{c}{\hspace{3pt}MT-B.} & \multicolumn{2}{c}{\hspace{3pt}Trans.} & \multicolumn{2}{c}{\hspace{3pt}Sum.} & \multicolumn{2}{c}{\hspace{3pt}QA} & \multicolumn{2}{c}{\hspace{3pt}Math} & \multicolumn{2}{c}{\hspace{3pt}RAG} \\",
        r"\cmidrule(l{4.5pt}r{0.5pt}){2-3}\cmidrule(l{4.5pt}r{0.5pt}){4-5}\cmidrule(l{4.5pt}r{0.5pt}){6-7}\cmidrule(l{4.5pt}r{0.5pt}){8-9}\cmidrule(l{4.5pt}r{0.5pt}){10-11}\cmidrule(l{4.5pt}r{0.5pt}){12-13}\cmidrule(l{4.5pt}r{0.5pt}){14-15}\cmidrule(l{4.5pt}r{0.5pt}){16-17}\cmidrule(l{4.5pt}r{0.5pt}){18-19}\cmidrule(l{4.5pt}r{0.5pt}){20-21}\cmidrule(l{4.5pt}r{0.5pt}){22-23}\cmidrule(l{4.5pt}){24-25}",
        r" & Spd. & $\tau$ & Spd. & $\tau$ & Spd. & $\tau$ & Spd. & $\tau$ & Spd. & $\tau$ & Spd. & $\tau$ & Spd. & $\tau$ & Spd. & $\tau$ & Spd. & $\tau$ & Spd. & $\tau$ & Spd. & $\tau$ & Spd. & $\tau$ \\",
    ]


def require_quality(group: dict) -> None:
    source = group.get("source", group.get("dataset", "benchmark"))
    if "correct" not in group:
        raise ValueError(f"Missing correctness scores for {source}; run quality scoring and pass "
                         "--quality-dir to collect_benchmarks.py")
    if group["completed"] == 0:
        raise ValueError(f"No completed requests for {source}; complete evaluation before generating tables")


def write_tex(output: Path, content: str) -> None:
    """Write one standalone table to a UTF-8 LaTeX file."""
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(content + "\n", encoding="utf-8")
