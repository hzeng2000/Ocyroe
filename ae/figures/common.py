"""Shared plotting palette, typography, and PDF/PNG output."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Unified ICML/ACL publication palette (colorblind-friendly, restrained)
INK = "#1E242B"
MUTED = "#556270"
GRID = "#E2E8F0"
BLUE_OCY = "#1E5AA8"      # Ocyroe primary
BLUE_SOFT = "#5D8FC2"     # Non-thinking / retained path
BLUE_PALE = "#E6F0FA"
ORANGE_ALERT = "#C96028"  # Thinking / pruned / DominoTree
RED_DEEP = "#A63429"      # DDTree
TEAL = "#26827A"          # DFlash
AMBER = "#C78D20"         # Domino
PURPLE = "#745096"        # EAGLE-3
OLIVE = "#5C7F2E"         # DSpark
GRAY_AR = "#5A6570"       # AR baseline


def set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Liberation Sans", "DejaVu Sans", "Arial"],
            "font.size": 8.0,
            "axes.titlesize": 8.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 6.9,
            "axes.linewidth": 0.65,
            "axes.edgecolor": INK,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "mathtext.fontset": "stixsans",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def save_all(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(
            out_dir / f"{stem}.{ext}",
            dpi=320,
            facecolor="white",
            bbox_inches="tight",
            pad_inches=0.04,
        )
    plt.close(fig)
