"""Generate Figure 4 from its summary JSON inputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import (
    MUTED,
    GRID,
    BLUE_OCY,
    BLUE_SOFT,
    BLUE_PALE,
    ORANGE_ALERT,
    RED_DEEP,
    TEAL,
    AMBER,
    PURPLE,
    OLIVE,
    GRAY_AR,
    save_all,
    set_style,
)

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def plot_fig4_scaling_and_transfer(swe_context: dict, concurrency: dict, verifier_transfer: dict, out_dir: Path) -> None:
    """Fig. 4 (full-width 3-panel evaluation): Context scaling, concurrency, and cross-method transfer."""
    fig = plt.figure(figsize=(7.85, 2.36))
    gs = fig.add_gridspec(
        1, 3, width_ratios=[1.12, 1.08, 1.12],
        wspace=0.33, left=0.065, right=0.985, top=0.80, bottom=0.19,
    )
    ax_a = fig.add_subplot(gs[0])
    ax_b = fig.add_subplot(gs[1])
    ax_c = fig.add_subplot(gs[2])

    # ---------- Panel (a): SWE-bench Context-Length Scaling ----------
    ctx = swe_context["methods"]
    xb = np.array([0, 1, 2])
    b_labels = ["<16K", "16K–32K", "32K–40K"]

    def get_tps(key: str) -> list[float]:
        return [g["decode_tps"] for g in ctx[key]["groups"]]

    series_a = [
        ("ocyroe", "Ocyroe (ours)", BLUE_OCY, "o", "-", 2.1, 7),
        ("eagle3", "EAGLE-3", PURPLE, "^", "-", 1.35, 5),
        ("domino", "Domino", AMBER, "s", "-", 1.35, 4),
        ("dflash", "DFlash", TEAL, "v", "-", 1.3, 3),
        ("dspark", "DSpark", OLIVE, "P", "-.", 1.35, 4),
        ("dominotree", "DominoTree", ORANGE_ALERT, "D", "-", 1.45, 5),
        ("ddtree", "DDTree", RED_DEEP, "x", "--", 1.3, 3),
        ("ar", "AR", GRAY_AR, None, ":", 1.35, 2),
    ]
    for key, lbl, col, mk, ls, lw, zo in series_a:
        ax_a.plot(xb, get_tps(key), label=lbl, color=col, marker=mk, ms=4.4 if key == "ocyroe" else 3.5, ls=ls, lw=lw, zorder=zo)

    # Clean strictly-monotonic right-edge annotations at 32K-40K (zero crossing leaders)
    # (Domino 217 overlaps EAGLE-3 219; full numbers appear in Appendix Table 10)
    ann_a = [
        ("ocyroe", get_tps("ocyroe")[2], BLUE_OCY, True, False),
        ("eagle3", 222.0, PURPLE, False, True),
        ("dflash", 191.0, TEAL, False, True),
        ("ar", 170.0, GRAY_AR, False, True),
        ("dspark", 149.0, OLIVE, False, True),
        ("dominotree", 128.0, ORANGE_ALERT, True, True),
        ("ddtree", get_tps("ddtree")[2], RED_DEEP, False, False),
    ]
    for key, y_txt, col, bold, use_leader in ann_a:
        y_val = get_tps(key)[2]
        lbl_str = f"{y_val:.0f}"
        if use_leader:
            ax_a.plot([2.04, 2.13], [y_val, y_txt], color=col, alpha=0.45, lw=0.65, zorder=2)
            x_txt = 2.15
        else:
            x_txt = 2.08
        ax_a.text(
            x_txt, y_txt, lbl_str,
            ha="left", va="center",
            fontsize=6.3 if key == "ocyroe" else 5.65,
            color=col, fontweight="bold" if bold else "normal",
        )

    ax_a.set_xticks(xb)
    ax_a.set_xticklabels(b_labels, fontsize=6.5)
    ax_a.set_xlabel("Input context length", labelpad=3)
    ax_a.set_xlim(-0.18, 2.46)
    peak_a = max(max(get_tps(key)) for key, *_ in series_a)
    ax_a.set_ylim(75, 515 if peak_a <= 515 else peak_a * 1.1)
    ax_a.set_yticks([100, 200, 300, 400, 500])
    ax_a.set_ylabel("Decode throughput (tok/s)", labelpad=3)
    ax_a.set_title("(a) Context scaling (SWE-bench)", loc="left", pad=7)
    ax_a.spines[["top", "right"]].set_visible(False)
    ax_a.tick_params(axis="both", length=0, pad=3)
    ax_a.set_axisbelow(True)
    ax_a.grid(axis="y", color=GRID, lw=0.55)

    # ---------- Panel (b): Concurrency Scaling C=1..8 (300 s closed-loop steady state) ----------
    conc = concurrency["results"]
    x_pos = np.array([0, 1, 2, 3])

    def get_conc(method: str) -> list[float]:
        return [conc[method][c]["steady_tps"] for c in ("1", "2", "4", "8")]

    series_b = [
        ("ar", GRAY_AR, None, ":", 1.35, 2),
        ("eagle3", PURPLE, "^", "-", 1.2, 3),
        ("ddtree", RED_DEEP, "x", "--", 1.2, 3),
        ("dominotree", ORANGE_ALERT, "D", "-", 1.35, 4),
        ("domino", AMBER, "s", "-", 1.2, 3),
        ("dflash", TEAL, "v", "-", 1.2, 3),
        ("dspark", OLIVE, "P", "-.", 1.35, 4),
    ]
    for key, col, mk, ls, lw, zo in series_b:
        ax_b.plot(x_pos, get_conc(key), color=col, marker=mk, ms=3.4, ls=ls, lw=lw, zorder=zo)
    y_ocy = get_conc("ocyroe")
    y_b16 = get_conc("ocyroe-b16")
    ax_b.plot(x_pos, y_b16, color=BLUE_SOFT, marker="o", ms=3.6, mfc="white", mew=1.1, ls="--", lw=1.6, zorder=5)
    ax_b.plot(x_pos, y_ocy, color=BLUE_OCY, marker="o", ms=4.3, lw=2.0, zorder=6)

    y_ds = get_conc("dspark")
    y_dt = get_conc("dominotree")
    y_ar = get_conc("ar")
    ax_b.text(3.09, y_b16[3] + 90, f"{y_b16[3]:.0f}", ha="left", va="center", fontsize=6.2, color=BLUE_SOFT, fontweight="bold")
    ax_b.text(3.09, y_ds[3] - 30, f"{y_ds[3]:.0f}", ha="left", va="center", fontsize=5.8, color=OLIVE)
    ax_b.text(3.09, y_ocy[3] - 200, f"{y_ocy[3]:.0f}", ha="left", va="center", fontsize=6.2, color=BLUE_OCY, fontweight="bold")
    ax_b.text(3.09, y_dt[3] + 70, f"{y_dt[3]:.0f}", ha="left", va="center", fontsize=5.8, color=ORANGE_ALERT, fontweight="bold")
    ax_b.text(3.09, y_ar[3] - 90, f"{y_ar[3]:.0f}", ha="left", va="center", fontsize=5.8, color=GRAY_AR)

    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels(["1", "2", "4", "8"], fontsize=6.5)
    ax_b.set_xlabel("Concurrency (C)", labelpad=3)
    ax_b.set_xlim(-0.22, 3.68)
    peak_b = max(max(get_conc(key)) for key in [item[0] for item in series_b] + ['ocyroe', 'ocyroe-b16'])
    ax_b.set_ylim(0, 3330 if peak_b <= 3330 else peak_b * 1.1)
    ax_b.set_yticks([0, 1000, 2000, 3000])
    ax_b.set_ylabel("Steady-state throughput (tok/s)", labelpad=3)
    ax_b.set_title("(b) Concurrency (MATH-500)", loc="left", pad=7)
    ax_b.spines[["top", "right"]].set_visible(False)
    ax_b.tick_params(axis="both", length=0, pad=3)
    ax_b.set_axisbelow(True)
    ax_b.grid(axis="y", color=GRID, lw=0.55)

    # ---------- Panel (c): Cross-Method Verification Transfer ----------
    cm = {item["method"]: item for item in verifier_transfer["methods"]}
    m_order = [("dominotree", "DominoTree"), ("ddtree", "DDTree"), ("eagle3", "EAGLE-3 (tree)")]
    xc = np.array([0.0, 1.25, 2.50])
    wc = 0.36
    dxc = 0.21
    ref_v = [cm[k]["reference"]["decode_tps"] for k, _ in m_order]
    pre_v = [cm[k]["prefix"]["decode_tps"] for k, _ in m_order]
    gains = [(cm[k]["speedup"] - 1.0) * 100.0 for k, _ in m_order]

    ax_c.bar(xc - dxc, ref_v, width=wc, color="#B8C4D0", label="Unified verify", zorder=3)
    ax_c.bar(xc + dxc, pre_v, width=wc, color=BLUE_OCY, label="+ Decomposed", zorder=3)

    for i, (rv, pv, g) in enumerate(zip(ref_v, pre_v, gains)):
        ax_c.text(xc[i] - dxc, rv + 9, f"{rv:.0f}", ha="center", va="bottom", fontsize=5.95, color=MUTED)
        ax_c.text(xc[i] + dxc, pv + 9, f"{pv:.0f}", ha="center", va="bottom", fontsize=5.95, color=BLUE_OCY, fontweight="bold")
        ax_c.text(
            xc[i], max(rv, pv) + 52, f"{g:+.1f}%",
            ha="center", va="bottom", fontsize=6.05, color=BLUE_OCY, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.16", fc=BLUE_PALE, ec="none"),
        )

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([lbl for _, lbl in m_order], fontsize=6.45)
    ax_c.set_xlabel("Baseline (MATH-500)", labelpad=3)
    ax_c.set_xlim(-0.62, 3.12)
    peak_c = max(ref_v + pre_v)
    ax_c.set_ylim(0, 645 if peak_c + 80 <= 645 else (peak_c + 80) * 1.1)
    ax_c.set_yticks([0, 150, 300, 450, 600])
    ax_c.set_ylabel("Decode throughput (tok/s)", labelpad=3)
    ax_c.set_title("(c) Verifier on tree baselines", loc="left", pad=7)
    ax_c.spines[["top", "right"]].set_visible(False)
    ax_c.tick_params(axis="both", length=0, pad=3)
    ax_c.set_axisbelow(True)
    ax_c.grid(axis="y", color=GRID, lw=0.55)
    ax_c.legend(
        loc="upper right", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=6.05,
        handlelength=1.0, handletextpad=0.36, borderpad=0.1, labelspacing=0.22,
    )

    shared_handles = [
        Line2D([0], [0], color=BLUE_OCY, marker="o", ms=4.0, lw=2.0, label="Ocyroe (ours)"),
        Line2D([0], [0], color=BLUE_SOFT, marker="o", ms=3.6, mfc="white", mew=1.1, ls="--", lw=1.6, label="Ocyroe (16-node)"),
        Line2D([0], [0], color=PURPLE, marker="^", ms=3.5, lw=1.35, label="EAGLE-3"),
        Line2D([0], [0], color=AMBER, marker="s", ms=3.5, lw=1.35, label="Domino"),
        Line2D([0], [0], color=TEAL, marker="v", ms=3.5, lw=1.3, label="DFlash"),
        Line2D([0], [0], color=OLIVE, marker="P", ms=3.6, ls="-.", lw=1.35, label="DSpark"),
        Line2D([0], [0], color=ORANGE_ALERT, marker="D", ms=3.5, lw=1.45, label="DominoTree"),
        Line2D([0], [0], color=RED_DEEP, marker="x", ms=3.7, ls="--", lw=1.3, label="DDTree"),
        Line2D([0], [0], color=GRAY_AR, ls=":", lw=1.35, label="AR"),
    ]
    fig.legend(
        handles=shared_handles,
        loc="upper center",
        bbox_to_anchor=(0.525, 0.992),
        ncol=9,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#E2E8F0",
        fontsize=6.0,
        handlelength=1.35,
        handletextpad=0.32,
        columnspacing=0.95,
        borderpad=0.32,
    )

    save_all(fig, out_dir, "fig4_scaling_and_transfer")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--swe-context", type=Path, required=True, help="SWE context summary JSON file")
    parser.add_argument("--verifier-transfer", type=Path, required=True, help="Verifier transfer summary JSON file")
    parser.add_argument("--concurrency", type=Path, required=True, help="Concurrency summary JSON file")
    parser.add_argument("--output", type=Path, required=True, help="Directory for PDF and PNG figures")
    args = parser.parse_args()
    swe_context = json.loads(args.swe_context.read_text(encoding="utf-8"))
    concurrency = json.loads(args.concurrency.read_text(encoding="utf-8"))
    verifier_transfer = json.loads(args.verifier_transfer.read_text(encoding="utf-8"))
    set_style()
    plot_fig4_scaling_and_transfer(swe_context, concurrency, verifier_transfer, args.output)


if __name__ == "__main__":
    main()
