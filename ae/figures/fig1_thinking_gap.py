"""Generate Figure 1 from its summary JSON inputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import (
    INK,
    MUTED,
    GRID,
    BLUE_OCY,
    BLUE_SOFT,
    ORANGE_ALERT,
    GRAY_AR,
    save_all,
    set_style,
)

import matplotlib.pyplot as plt
import numpy as np


def plot_fig1_thinking_gap(results: dict, out_dir: Path) -> None:
    """Fig. 1 (single-column): Non-thinking vs. Thinking speedup on Qwen3-4B MATH-500."""
    m4b = results["models"]["4B"]
    ar_nt = m4b["nonthinking"]["ar"]["MATH-500"]["decode_tps"]
    ar_th = m4b["thinking"]["ar"]["MATH-500"]["decode_tps"]

    baselines = [
        ("eagle3", "EAGLE-3"),
        ("dflash", "DFlash"),
        ("domino", "Domino"),
        ("ddtree", "DDTree"),
        ("dspark", "DSpark"),
        ("dominotree", "DominoTree"),
    ]

    labels = [lbl for _, lbl in baselines] + ["Ocyroe (ours)"]
    nt_vals = [m4b["nonthinking"][k]["MATH-500"]["decode_tps"] / ar_nt for k, _ in baselines]
    th_vals = [m4b["thinking"][k]["MATH-500"]["decode_tps"] / ar_th for k, _ in baselines]

    ocy_nt = results["mode_transfer"]["nonthinking"]["decode_tps"] / ar_nt
    ocy_th = m4b["thinking"]["ocyroe"]["MATH-500"]["decode_tps"] / ar_th
    nt_vals.append(ocy_nt)
    th_vals.append(ocy_th)

    fig, ax = plt.subplots(figsize=(4.05, 2.22))

    x = np.array([0.0, 1.05, 2.10, 3.15, 4.20, 5.38, 7.08])
    w = 0.34
    dx = 0.195

    ax.axvspan(6.26, 7.86, color="#EDF3FA", zorder=0, lw=0)
    ax.axvline(6.26, color="#B8C7D9", lw=0.75, ls=(0, (3, 2)), zorder=1)

    ax.bar(
        x[:-1] - dx, nt_vals[:-1], width=w, color=BLUE_SOFT, edgecolor="none",
        label="Non-thinking", zorder=3,
    )
    ax.bar(
        x[:-1] + dx, th_vals[:-1], width=w, color=ORANGE_ALERT, edgecolor="none",
        label="Thinking", zorder=3,
    )
    ax.bar(
        [x[-1] - dx], [nt_vals[-1]], width=w, color="#2A65A3", edgecolor=INK, lw=0.55, zorder=3,
    )
    ax.bar(
        [x[-1] + dx], [th_vals[-1]], width=w, color="#B54916", edgecolor=INK, lw=0.55, zorder=3,
    )

    for i, (vn, vt) in enumerate(zip(nt_vals, th_vals)):
        ax.text(
            x[i] - dx - 0.09, vn + 0.07, f"{vn:.2f}",
            ha="left", va="bottom", fontsize=5.95, rotation=42, rotation_mode="anchor",
            color=MUTED if i < 6 else INK, fontweight="bold" if i == 6 else "normal",
        )
        ax.text(
            x[i] + dx - 0.09, vt + 0.07, f"{vt:.2f}",
            ha="left", va="bottom", fontsize=5.95, rotation=42, rotation_mode="anchor",
            color=ORANGE_ALERT if i < 6 else "#99360B", fontweight="bold",
        )
        drop = 100.0 * (vt - vn) / vn
        # EAGLE-3's negligible difference omits the drop badge.
        if i in (1, 2, 3, 4, 5, 6):
            top_y = max(vn, vt) + 0.62
            ax.text(
                x[i], top_y, f"{drop:+.0f}%" if drop > 0 else f"{drop:.0f}%",
                ha="center", va="bottom", fontsize=5.8,
                color="#9A3412" if i < 6 else BLUE_OCY, fontweight="bold",
                bbox=dict(
                    boxstyle="round,pad=0.14",
                    fc="#FEF0E8" if i < 6 else "#DCE8F7",
                    ec="none",
                ),
            )

    ax.axhline(1.0, color=GRAY_AR, lw=0.8, ls=(0, (3, 2.5)), zorder=2)
    ax.text(8.22, 1.08, "AR", ha="right", va="bottom", fontsize=6.2, color=GRAY_AR)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.25)
    ax.get_xticklabels()[-1].set_fontweight("bold")
    ax.get_xticklabels()[-1].set_color(BLUE_OCY)

    ax.set_xlim(-0.56, 8.28)
    ax.set_ylim(0, 5.18)
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.set_ylabel("Speedup over AR (×)", labelpad=4)

    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="both", length=0, pad=4)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=0.55)

    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.48, 1.02),
        ncol=2,
        frameon=False,
        handlelength=1.1,
        handletextpad=0.45,
        columnspacing=1.4,
        fontsize=7.2,
    )

    save_all(fig, out_dir, "fig1_thinking_gap")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmarks", type=Path, required=True, help="Benchmark summary JSON file")
    parser.add_argument("--output", type=Path, required=True, help="Directory for PDF and PNG figures")
    args = parser.parse_args()
    results = json.loads(args.benchmarks.read_text(encoding="utf-8"))
    set_style()
    plot_fig1_thinking_gap(results, args.output)


if __name__ == "__main__":
    main()
