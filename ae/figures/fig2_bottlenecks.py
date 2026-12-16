"""Generate Figure 2 from its summary JSON inputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import (
    INK,
    MUTED,
    GRID,
    BLUE_OCY,
    BLUE_PALE,
    ORANGE_ALERT,
    TEAL,
    AMBER,
    GRAY_AR,
    save_all,
    set_style,
)

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np


def draw_pruning_schematic(ax: plt.Axes) -> None:
    """Draw Panel (a) of Fig. 2 with generous internal spacing and exact top/bottom alignment."""
    ax.set_xlim(0.0, 10.55)
    ax.set_ylim(0.0, 1.0)
    ax.set_clip_on(False)
    ax.axis("off")

    stages = [
        (2.55, 0.0, 3.65, 1.0, "Token pruning", "top-2 · token prob.*", MUTED, False),
        (6.48, 0.0, 3.95, 1.0, "Tree pruning", "last slot · path prob.", INK, True),
    ]
    for sx, sy, sw, sh, title, sub, sub_col, sub_bold in stages:
        ax.add_patch(
            FancyBboxPatch(
                (sx, sy), sw, sh,
                boxstyle="round,pad=0,rounding_size=0.04",
                facecolor="#FAFBFC", edgecolor="#A8B5C2", lw=0.8, ls=(0, (4, 3)), zorder=1,
            )
        )
        ax.text(sx + sw / 2, 0.915, title, ha="center", va="center", fontsize=6.4, fontweight="bold", color=INK, zorder=3)
        ax.text(sx + sw / 2, 0.825, sub, ha="center", va="center", fontsize=5.2, color=sub_col, fontweight="bold" if sub_bold else "normal", zorder=3)

    def draw_cross(cx: float, cy: float) -> None:
        rx, ry = 0.14, 0.032
        ax.plot([cx - rx, cx + rx], [cy - ry, cy + ry], color=ORANGE_ALERT, lw=1.45, solid_capstyle="round", zorder=6)
        ax.plot([cx - rx, cx + rx], [cy + ry, cy - ry], color=ORANGE_ALERT, lw=1.45, solid_capstyle="round", zorder=6)

    y_mid = 0.41
    ax.plot([0.46, 1.72], [y_mid, y_mid], color=BLUE_OCY, lw=4.6, solid_capstyle="butt", zorder=2)
    ax.text(1.09, y_mid + 0.21, "Draft: 0.80", ha="center", va="center", fontsize=5.25, color="#234C78", fontweight="bold")
    ax.text(1.09, y_mid + 0.13, "Target: 0.80", ha="center", va="center", fontsize=5.25, color="#9A3F13", fontweight="bold")

    branches = [
        ("c", 0.67, 0.50, 0.10, 0.56, 10.05, BLUE_OCY, True),
        ("d", 0.41, 0.35, 0.35, 0.24, 9.72, ORANGE_ALERT, False),
        ("e", 0.15, 0.15, 0.55, None, 5.75, ORANGE_ALERT, False),
    ]
    for tok, by, qb, pc, qp, ex, col, kept in branches:
        p_path = 0.80 * pc
        lw = max(1.0, 5.8 * p_path)
        ax.plot([1.72, 3.12, ex], [y_mid, by, by], color=col, lw=lw, solid_joinstyle="round", solid_capstyle="butt", zorder=2)
        ax.scatter(
            [3.12], [by], s=98, marker="o",
            facecolor=BLUE_PALE if kept else "white", edgecolor=col, linewidths=0.9, zorder=4,
        )
        ax.text(3.12, by, tok, ha="center", va="center", fontsize=6.0, fontweight="bold", color=INK, zorder=5)

        dy_lbl = 0.068 if tok == "e" else 0.062
        ax.text(4.80, by + dy_lbl, f"Draft*:  {qb:.2f}", ha="center", va="center", fontsize=5.15, color="#3A648F")
        ax.text(4.80, by - dy_lbl, f"Target*: {pc:.2f}", ha="center", va="center", fontsize=5.15, color="#A85225")

        if qp is not None:
            ax.text(8.18, by + 0.062, f"Draft:  {qp:.2f}", ha="center", va="center", fontsize=5.3, color="#234C78", fontweight="bold")
            ax.text(8.18, by - 0.062, f"Target: {p_path:.2f}", ha="center", va="center", fontsize=5.3, color="#9A3F13", fontweight="bold")

        if kept:
            ax.annotate(
                "", xy=(ex + 0.20, by), xytext=(ex - 0.10, by),
                arrowprops=dict(arrowstyle="-|>", color=BLUE_OCY, lw=1.0, mutation_scale=7.5), zorder=5,
            )
        else:
            draw_cross(ex, by)

    ax.scatter([0.46], [y_mid], s=104, marker="o", facecolor="white", edgecolor=INK, linewidths=0.9, zorder=4)
    ax.text(0.46, y_mid, "r", ha="center", va="center", fontsize=6.0, fontweight="bold", color=INK, zorder=5)
    ax.text(0.46, y_mid - 0.125, "root", ha="center", va="center", fontsize=5.35, color=MUTED)

    ax.scatter([1.72], [y_mid], s=104, marker="o", facecolor=BLUE_PALE, edgecolor=BLUE_OCY, linewidths=0.9, zorder=4)
    ax.text(1.72, y_mid, "a", ha="center", va="center", fontsize=6.0, fontweight="bold", color=INK, zorder=5)

    ly = -0.17
    ax.text(0.08, ly, "Width: target prob.", ha="left", va="center", fontsize=5.55, color=MUTED, clip_on=False)
    ax.plot([4.50, 5.10], [ly, ly], color=BLUE_OCY, lw=2.2, zorder=4, clip_on=False)
    ax.text(5.30, ly, "Retained", ha="left", va="center", fontsize=5.65, color=INK, clip_on=False)
    ax.plot([7.45, 8.05], [ly, ly], color=ORANGE_ALERT, lw=3.4, zorder=4, clip_on=False)
    ax.text(8.25, ly, "Pruned", ha="left", va="center", fontsize=5.65, color=INK, clip_on=False)

    ax.set_title("(a) Two-stage pruning", loc="left", pad=7)


def plot_fig2_coupled_bottlenecks(swe_context: dict, pruning: dict, concurrency: dict, out_dir: Path) -> None:
    """Fig. 2 (compact full-width 1x3 diagnostic): Generous spacing across all three panels."""
    fig = plt.figure(figsize=(7.85, 2.15))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.54, 1.18, 1.12], wspace=0.28, top=0.86, bottom=0.22)
    ax_a = fig.add_subplot(gs[0])
    ax_b = fig.add_subplot(gs[1])
    ax_c = fig.add_subplot(gs[2])

    # ---------- Panel (a): Two-stage pruning schematic ----------
    draw_pruning_schematic(ax_a)

    # ---------- Panel (b): Clean pruned-rate bar chart (Domino on thinking traces) ----------
    before = pruning["before_domino"]
    xb = np.array([0.0, 1.44, 2.68, 3.92, 5.16])
    vals_b = [
        before["token_pruned_pct"],
        before["tree_pruned_pct"][4],  # 0.8-1.0
        before["tree_pruned_pct"][3],  # 0.6-0.8
        before["tree_pruned_pct"][2],  # 0.4-0.6
        before["tree_pruned_pct"][1],  # 0.2-0.4
    ]
    lbls_b = ["Top-64", "0.8–1.0", "0.6–0.8", "0.4–0.6", "0.2–0.4"]
    bar_colors = ["#B85020", "#D97B48", "#D26E39", "#C96028", "#BA511E"]

    ax_b.axvline(0.72, color="#CBD5E1", lw=0.8, ls=":", zorder=1)
    ax_b.bar(xb, vals_b, width=0.68, color=bar_colors, edgecolor="none", zorder=3)

    for px, py in zip(xb, vals_b):
        ax_b.text(px, py + 0.85, f"{py:.1f}%", ha="center", va="bottom", fontsize=5.6, color="#8F350D", fontweight="bold")

    ax_b.text(0.0, 34.5, "Token", ha="center", va="center", fontsize=6.0, color=MUTED, fontweight="bold")
    ax_b.text(2.06, 34.5, "Tree", ha="center", va="center", fontsize=6.0, color=MUTED, fontweight="bold")

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(lbls_b, fontsize=5.35)
    ax_b.set_xlim(-0.58, 5.74)
    ax_b.set_ylim(0, 40.5)
    ax_b.set_yticks([0, 10, 20, 30, 40])
    ax_b.set_ylabel("Pruned rate (%)", labelpad=3)
    ax_b.text(3.30, -6.5, "Target path probability", ha="center", va="top", fontsize=6.6, color=INK, clip_on=False)
    ax_b.set_title("(b) Likely targets dropped", loc="left", pad=7)
    ax_b.spines[["top", "right"]].set_visible(False)
    ax_b.tick_params(axis="both", length=0, pad=3.5)
    ax_b.set_axisbelow(True)
    ax_b.grid(axis="y", color=GRID, lw=0.55)

    # ---------- Panel (c): Verification speedup inversion (SWE 32K-40K & C=4) ----------
    ctx = swe_context["methods"]
    ar_32k = ctx["ar"]["groups"][2]["decode_tps"]
    dom_32k = ctx["domino"]["groups"][2]["decode_tps"]
    dfl_32k = ctx["dflash"]["groups"][2]["decode_tps"]
    dt_32k = ctx["dominotree"]["groups"][2]["decode_tps"]

    tau_dom_32k = ctx["domino"]["groups"][2]["accepted_length"]
    tau_dfl_32k = ctx["dflash"]["groups"][2]["accepted_length"]
    tau_dt_32k = ctx["dominotree"]["groups"][2]["accepted_length"]

    conc = concurrency["results"]
    ar_c4 = conc["ar"]["4"]["steady_tps"]
    dom_c4 = conc["domino"]["4"]["steady_tps"]
    dfl_c4 = conc["dflash"]["4"]["steady_tps"]
    dt_c4 = conc["dominotree"]["4"]["steady_tps"]

    tau_dom_c4 = conc["domino"]["4"]["accepted_length"]
    tau_dfl_c4 = conc["dflash"]["4"]["accepted_length"]
    tau_dt_c4 = conc["dominotree"]["4"]["accepted_length"]

    xc = np.array([0.0, 1.50])
    wc = 0.31
    step = 0.35
    vals_dom = [dom_32k / ar_32k, dom_c4 / ar_c4]
    vals_dfl = [dfl_32k / ar_32k, dfl_c4 / ar_c4]
    vals_dt = [dt_32k / ar_32k, dt_c4 / ar_c4]

    ax_c.bar(xc - step, vals_dom, width=wc, color=AMBER, label="Domino", zorder=3)
    ax_c.bar(xc, vals_dfl, width=wc, color=TEAL, label="DFlash", zorder=3)
    ax_c.bar(xc + step, vals_dt, width=wc, color=ORANGE_ALERT, label="DominoTree", zorder=3)

    # Single clean speedup number on top of each bar; accepted length tau cleanly inside each bar!
    bar_items = [
        (xc[0] - step, vals_dom[0], tau_dom_32k, "#8A5C0C", False),
        (xc[0], vals_dfl[0], tau_dfl_32k, TEAL, False),
        (xc[0] + step, vals_dt[0], tau_dt_32k, "#9A3412", True),
        (xc[1] - step, vals_dom[1], tau_dom_c4, "#8A5C0C", False),
        (xc[1], vals_dfl[1], tau_dfl_c4, TEAL, False),
        (xc[1] + step, vals_dt[1], tau_dt_c4, "#9A3412", True),
    ]
    for px, py, tau_v, col, is_dt in bar_items:
        ax_c.text(
            px, py + 0.05, f"{py:.2f}",
            ha="center", va="bottom", fontsize=5.8,
            color=col, fontweight="bold" if is_dt else "normal",
            bbox=dict(boxstyle="round,pad=0.05", fc="white", ec="none", alpha=0.88) if (is_dt and py < 1.0) else None,
            zorder=5,
        )
        # Put tau cleanly inside the bar in crisp white text
        ax_c.text(
            px, py * 0.48, f"τ={tau_v:.1f}",
            ha="center", va="center", fontsize=5.2,
            color="white", fontweight="bold", zorder=5,
        )

    ax_c.axhspan(0, 1.0, color="#FDF4F0", alpha=0.60, zorder=0)
    ax_c.axhline(1.0, color=GRAY_AR, lw=0.8, ls=(0, (3, 2.5)), zorder=2)
    ax_c.text(0.75, 1.07, "AR", ha="center", va="bottom", fontsize=5.6, color=GRAY_AR, zorder=3)
    ax_c.text(0.75, 0.45, "slower\nthan AR", ha="center", va="center", fontsize=5.0, color="#9A3412", style="italic", linespacing=1.08, zorder=3)

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(["SWE 32K–40K\n(C=1)", "MATH-500\n(C=4)"], fontsize=6.15)
    ax_c.set_xlim(-0.56, 2.06)
    ax_c.set_ylim(0, 2.55)
    ax_c.set_yticks([0, 1, 2])
    ax_c.set_ylabel("Speedup over AR (×)", labelpad=3)
    ax_c.set_title("(c) Higher τ, lower speedup", loc="left", pad=7)
    ax_c.legend(
        loc="upper left", bbox_to_anchor=(0.0, 0.99), ncol=1, frameon=True,
        facecolor="white", framealpha=0.94, edgecolor="#E2E8F0",
        handlelength=0.95, handletextpad=0.32, borderpad=0.18, labelspacing=0.16, fontsize=5.55,
    )
    ax_c.spines[["top", "right"]].set_visible(False)
    ax_c.tick_params(axis="both", length=0, pad=3.5)
    ax_c.set_axisbelow(True)
    ax_c.grid(axis="y", color=GRID, lw=0.55)

    save_all(fig, out_dir, "fig2_coupled_bottlenecks")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--swe-context", type=Path, required=True, help="SWE context summary JSON file")
    parser.add_argument("--pruning", type=Path, required=True, help="Pruning summary JSON file")
    parser.add_argument("--concurrency", type=Path, required=True, help="Concurrency summary JSON file")
    parser.add_argument("--output", type=Path, required=True, help="Directory for PDF and PNG figures")
    args = parser.parse_args()
    swe_context = json.loads(args.swe_context.read_text(encoding="utf-8"))
    pruning = json.loads(args.pruning.read_text(encoding="utf-8"))
    concurrency = json.loads(args.concurrency.read_text(encoding="utf-8"))
    set_style()
    plot_fig2_coupled_bottlenecks(swe_context, pruning, concurrency, args.output)


if __name__ == "__main__":
    main()
