#!/usr/bin/env python3
"""Unified Nature / IJCV publication figure style (600 DPI, 122 mm svjour3 width).

Design principles:
- Crisp sans-serif (Arial / DejaVu Sans) typography for high legibility at 6-8 pt
  inside Springer svjour3's 122 mm single-column text width.
- Colorblind-safe, high-contrast scientific palette (Okabe-Ito / Nature-inspired):
    NAVY   #1B263B  (primary ink, Oracle, headings)
    SLATE  #4A5568  (secondary ink, annotations)
    BLUE   #1D63B8  (CMC / SOF / ByteTrack)
    TEAL   #0F8B6D  (UC-CMC / BoT-SORT / UAVDT)
    VERM   #D94E2A  (No CMC / failures / OC-SORT)
    AMBER  #C97B16  (Causal interventions I1-I3 / Deep OC-SORT)
    PURPLE #6C5CE7  (StrongSORT)
    PINK   #C44D86  (Hybrid-SORT DIoU)
    FOREST #1B7F3A  (BoostTrack)
    CRIMSON#B83B3B  (OccluBoost)
    DEEPB  #16425B  (TrackTrack)
- Subtle horizontal gridlines, no top/right spines, crisp 0.65 pt axes, outward/short
  ticks, bold lowercase Nature-style panel labels (a, b, c, d).
"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "figdata" / "v3" if (ROOT / "figdata" / "v3").exists() else ROOT / "results"
VIS = ROOT / "figdata" / "vis_assets" if (ROOT / "figdata" / "vis_assets").exists() else ROOT / "results" / "vis_assets"
TAB = ROOT / "paper" / "tables" if (ROOT / "paper" / "tables").exists() else ROOT / "paper_tables"
OUT = ROOT / "paper" / "figs" if (ROOT / "paper").exists() else ROOT / "figs"
OUT.mkdir(parents=True, exist_ok=True)

MM = 1.0 / 25.4
W_FULL = 122.0 * MM      # svjour3 exact textwidth (~4.80 in)

# Core Nature/IJCV palette
NAVY    = "#1B263B"
INK     = "#1E242B"
INK2    = "#52606D"
MUTED   = "#9AA5B1"
BORDER  = "#CBD2D9"
BG_SOFT = "#F7F9FC"

BLUE    = "#1D63B8"   # CMC / SOF / ByteTrack
BLUE_BG = "#EAF2FC"
TEAL    = "#0F8B6D"   # UC-CMC / BoT-SORT / UAVDT
TEAL_BG = "#E6F5F0"
VERM    = "#D94E2A"   # No CMC / alert / OC-SORT
VERM_BG = "#FDEEE9"
AMBER   = "#C97B16"   # Interventions / Deep OC-SORT
AMBER_BG= "#FDF4E3"
PURPLE  = "#6B5B95"   # StrongSORT
PINK    = "#C44D86"   # Hybrid-SORT
FOREST  = "#1E7E34"   # BoostTrack
CRIMSON = "#B83232"   # OccluBoost
DEEPB   = "#133C55"   # TrackTrack

TRACKER_COL = {
    "bytetrack":  BLUE,
    "ocsort":     VERM,
    "botsort":    TEAL,
    "deepocsort": AMBER,
    "hybridsort": PINK,
    "boosttrack": FOREST,
    "strongsort": PURPLE,
    "occluboost": CRIMSON,
    "tracktrack": DEEPB,
}

TRACKER_MARK = {
    "bytetrack":  "o",
    "ocsort":     "s",
    "botsort":    "^",
    "deepocsort": "D",
    "hybridsort": "v",
    "boosttrack": "P",
    "strongsort": "h",
    "occluboost": "X",
    "tracktrack": "*",
}

TRACKER_NAME = {
    "bytetrack":  "ByteTrack",
    "ocsort":     "OC-SORT",
    "botsort":    "BoT-SORT",
    "deepocsort": "Deep OC-SORT",
    "hybridsort": "Hybrid-SORT",
    "boosttrack": "BoostTrack",
    "strongsort": "StrongSORT",
    "occluboost": "OccluBoost",
    "tracktrack": "TrackTrack",
    "sfsort":     "SFSORT",
}


def apply_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "stixsans",
        "font.size": 7.0,
        "axes.titlesize": 7.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.2,
        "axes.linewidth": 0.65,
        "axes.edgecolor": "#334155",
        "axes.labelcolor": INK,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.frameon": False,
        "legend.fontsize": 6.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.linestyle": "-",
        "grid.linewidth": 0.45,
        "grid.alpha": 0.22,
        "grid.color": "#94A3B8",
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.025,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def panel_letter(ax, letter: str, dx: float = -0.15, dy: float = 1.05):
    """Nature-style bold lowercase panel label."""
    ax.text(
        dx, dy, letter,
        transform=ax.transAxes,
        fontsize=9.2, fontweight="bold",
        va="bottom", ha="left", color=NAVY,
    )


def style_axis(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")
    ax.grid(False)
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle="-", linewidth=0.45, color="#CBD5E1", alpha=0.65, zorder=0)
        ax.set_axisbelow(True)


apply_style()
