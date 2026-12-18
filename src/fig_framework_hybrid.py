#!/usr/bin/env python3
"""Render Fig. 2: Minimalist IJCV Architecture Diagram (160 mm double-column).

Design principles:
  - Strictly monochrome single light-tint palette (soft academic ice-blue + white/slate)
  - Strictly orthogonal (horizontal / vertical / 90-deg Manhattan) arrows between all panels & sub-boxes
  - Classic CVPR/IJCV isometric 3D neural network modules (YOLO11l, OSNet, VGGT-1B, LK/FFT)
  - Compact layout with centered typography, zero algebraic formulas, and zero AI-style
    numbering badges (no Stage I/II/III, C1-C4, or I1-I3)

Output: paper/figs/fig_framework.png (600 DPI).
"""
from __future__ import annotations

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon
import numpy as np

import ijcv_style as S

VIS = S.VIS
OUT = S.OUT / "fig_framework.png"

# Strictly ONE light accent hue (Academic Ice-Blue) + neutral white/slate
TINT_BG    = "#F4F8FC"
TINT_CARD  = "#EBF3FA"
TINT_3D_T  = "#E3EFFA"
TINT_3D_F  = "#C6DDF1"
TINT_3D_S  = "#96BBE0"
ACCENT     = "#24527A"
INK        = "#1E293B"
INK2       = "#475569"
LINE_LIGHT = "#B8CCE0"


def add_box(ax, x, y, w, h, fc="white", ec=LINE_LIGHT, lw=0.8, ls="-", r=0.010, z=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
    )
    ax.add_patch(p)
    return p


def add_straight_arrow(ax, x1, y1, x2, y2, ls="-", lw=1.0, color=ACCENT, z=9, ms=5.8, halo=False):
    """Draw a strictly horizontal or vertical straight arrow."""
    if halo:
        ax.plot([x1, x2], [y1, y2], color="white", lw=lw + 2.2, solid_capstyle="butt", zorder=z - 1)
    a = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=f"-|>,head_length={ms*0.60},head_width={ms*0.33}",
        color=color, linewidth=lw, linestyle=ls, zorder=z,
        shrinkA=0.6, shrinkB=0.6,
    )
    ax.add_patch(a)
    return a


def add_ortho_arrow(ax, pts, ls="-", lw=1.0, color=ACCENT, z=8, ms=5.8, halo=False):
    """Draw a strictly horizontal/vertical orthogonal polyline ending with a crisp arrowhead."""
    xs = [p[0] for p in pts[:-1]]
    ys = [p[1] for p in pts[:-1]]
    if halo:
        ax.plot([p[0] for p in pts], [p[1] for p in pts],
                color="white", lw=lw + 2.2, solid_joinstyle="miter", zorder=z - 1)
    if len(pts) > 2:
        ax.plot(xs, ys, color=color, lw=lw, ls=ls, solid_joinstyle="miter", solid_capstyle="butt", zorder=z)
    a = FancyArrowPatch(
        pts[-2], pts[-1],
        arrowstyle=f"-|>,head_length={ms*0.60},head_width={ms*0.33}",
        color=color, linewidth=lw, linestyle=ls, zorder=z,
        shrinkA=0.0, shrinkB=0.6,
    )
    ax.add_patch(a)
    return a


def add_junction_dot(ax, x, y, color=ACCENT, z=10):
    ax.scatter([x], [y], s=10, color=color, edgecolor="white", lw=0.35, zorder=z)


def draw_3d_cuboid(ax, x, y, w, h, dx=0.0075, dy=0.011,
                   fc_f=TINT_3D_F, fc_t=TINT_3D_T, fc_s=TINT_3D_S,
                   ec=ACCENT, lw=0.55, z=4):
    front = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
    top   = [(x, y + h), (x + w, y + h), (x + w + dx, y + h + dy), (x + dx, y + h + dy)]
    side  = [(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w, y + h)]
    ax.add_patch(Polygon(front, closed=True, fc=fc_f, ec=ec, lw=lw, zorder=z))
    ax.add_patch(Polygon(top,   closed=True, fc=fc_t, ec=ec, lw=lw, zorder=z))
    ax.add_patch(Polygon(side,  closed=True, fc=fc_s, ec=ec, lw=lw, zorder=z))


def draw_3d_pyramid(ax, x0, yc, layers, gap=0.0038, dx=0.0055, dy=0.0085, z=4):
    cx = x0
    for (w, h) in layers:
        draw_3d_cuboid(ax, cx, yc - h / 2.0, w, h, dx=dx, dy=dy, z=z)
        cx += w + gap
    return cx + dx


def add_inset(fig, x, y, w, h, z=4, ec=ACCENT, lw=0.65):
    ax = fig.add_axes([x, y, w, h], zorder=z)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(lw)
        sp.set_edgecolor(ec)
    return ax


def main():
    im_prev = cv2.cvtColor(cv2.imread(str(VIS / "f2_prev.jpg")), cv2.COLOR_BGR2RGB)
    im_curr = cv2.cvtColor(cv2.imread(str(VIS / "f2_curr.jpg")), cv2.COLOR_BGR2RGB)

    fig = plt.figure(figsize=(6.30, 3.48), dpi=600, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # ======================================================================
    # COLUMN 1 (LEFT): AERIAL INPUT & CAUSAL INTERVENTIONS (x: 0.008..0.206)
    # ======================================================================
    add_box(ax, 0.008, 0.018, 0.198, 0.964, fc=TINT_BG, ec=LINE_LIGHT, lw=0.85, r=0.012, z=1)
    ax.text(0.107, 0.962, "Aerial Input & Interventions", fontsize=6.3, fontweight="bold",
            color=ACCENT, ha="center", va="top")

    # Consecutive aerial frame pair (y: 0.568..0.930)
    add_box(ax, 0.017, 0.568, 0.180, 0.362, fc="white", ec=LINE_LIGHT, lw=0.75, r=0.009, z=2)
    ax.text(0.107, 0.916, "Uncompensated UAV Video", fontsize=5.65, fontweight="bold",
            color=INK, ha="center", va="top")
    ax_p = add_inset(fig, 0.026, 0.722, 0.128, 0.150, z=3, ec=LINE_LIGHT, lw=0.6)
    ax_p.imshow(im_prev[120:700, 140:1120])
    ax_p.text(0.06, 0.90, "t-1", transform=ax_p.transAxes, fontsize=4.85, fontweight="bold",
              color="white", va="top", bbox=dict(boxstyle="round,pad=0.12", fc=ACCENT, alpha=0.85, ec="none"))
    ax_c = add_inset(fig, 0.052, 0.656, 0.136, 0.158, z=4, ec=ACCENT, lw=0.85)
    ax_c.imshow(im_curr[120:700, 140:1120])
    ax_c.text(0.06, 0.90, "t", transform=ax_c.transAxes, fontsize=4.85, fontweight="bold",
              color="white", va="top", bbox=dict(boxstyle="round,pad=0.12", fc=ACCENT, alpha=0.85, ec="none"))
    ax_c.annotate("", xy=(0.74, 0.25), xytext=(0.74, 0.65), xycoords="axes fraction",
                  arrowprops=dict(arrowstyle="-|>", color="white", lw=1.1, mutation_scale=5.8))
    ax.text(0.107, 0.612, "Platform shift couples ego-motion\nwith target motion (pose-free)",
            fontsize=4.75, color=INK2, ha="center", va="center", linespacing=1.18)

    # Controlled Causal Interventions (y: 0.032..0.532)
    add_box(ax, 0.017, 0.032, 0.180, 0.500, fc="white", ec=ACCENT, lw=0.75, ls="--", r=0.009, z=2)
    ax.text(0.107, 0.519, "Controlled Interventions", fontsize=5.7, fontweight="bold",
            color=ACCENT, ha="center", va="top")

    interventions = [
        (0.358, "Frame Subsampling",   "Keep every 1x / 2x / 4x / 8x frame\nScales inter-frame camera jump"),
        (0.200, "Virtual-Camera Warp", "In-bounds 0.72x roll & pan viewport\nProvides exact Oracle ceiling"),
        (0.044, "Warp Rotation Noise", "Controlled 0.05–4.0 deg jitter\nProbes peripheral lever-arm drift"),
    ]
    for iy, ititle, idesc in interventions:
        add_box(ax, 0.026, iy, 0.162, 0.138, fc=TINT_CARD, ec=LINE_LIGHT, lw=0.65, r=0.007, z=3)
        ax.text(0.107, iy + 0.121, ititle, fontsize=5.25, fontweight="bold",
                color=ACCENT, ha="center", va="top", zorder=4)
        ax.text(0.107, iy + 0.051, idesc, fontsize=4.65, color=INK2,
                ha="center", va="center", linespacing=1.20, zorder=4)

    # Strictly vertical arrow inside Column 1 (Video -> Controlled Interventions)
    add_straight_arrow(ax, 0.107, 0.568, 0.107, 0.532, ls="--", lw=0.95, ms=5.2)

    # ======================================================================
    # COLUMN 2 TOP: POSE-FREE EGO-MOTION MEASUREMENT (x: 0.248..0.664)
    # Sub-box widths 0.118 with clean 0.022 horizontal gaps for crisp arrows
    #   Box 2A: 0.258..0.376 (cx=0.317)
    #   Box 2B: 0.398..0.516 (cx=0.457)
    #   Box 2C: 0.538..0.654 (cx=0.596)
    # ======================================================================
    add_box(ax, 0.248, 0.546, 0.416, 0.436, fc=TINT_BG, ec=ACCENT, lw=0.85, r=0.012, z=1)
    ax.text(0.456, 0.954, "Pose-Free Ego-Motion Measurement (Ours)",
            fontsize=6.35, fontweight="bold", color=ACCENT, ha="center", va="center")

    # 2A: 2D Phase Correlation
    add_box(ax, 0.258, 0.564, 0.118, 0.354, fc="white", ec=LINE_LIGHT, lw=0.75, r=0.008, z=2)
    ax.text(0.317, 0.902, "2D Phase\nCorrelation", fontsize=5.35, fontweight="bold",
            color=INK, ha="center", va="top", linespacing=1.12)
    draw_3d_cuboid(ax, 0.278, 0.680, 0.024, 0.110, dx=0.0065, dy=0.011, z=4)
    draw_3d_cuboid(ax, 0.306, 0.680, 0.024, 0.110, dx=0.0065, dy=0.011, z=5)
    draw_3d_cuboid(ax, 0.334, 0.700, 0.019, 0.070, dx=0.0055, dy=0.009, fc_f=ACCENT, fc_t=TINT_3D_S, fc_s=INK, z=6)
    ax.text(0.317, 0.614, "Even-DFT FFT peak\nGlobal 2-DOF shift\n(no IMU / no pose)",
            fontsize=4.6, color=INK2, ha="center", va="center", linespacing=1.20)

    # 2B: Dose & Transient
    add_box(ax, 0.398, 0.564, 0.118, 0.354, fc="white", ec=LINE_LIGHT, lw=0.75, r=0.008, z=2)
    ax.text(0.457, 0.902, "Dose &\nTransient", fontsize=5.35, fontweight="bold",
            color=INK, ha="center", va="top", linespacing=1.12)
    ax_w = add_inset(fig, 0.406, 0.678, 0.102, 0.126, z=4, ec=LINE_LIGHT, lw=0.55)
    ax_w.set_facecolor(TINT_BG)
    tx = np.linspace(0, 1, 80)
    wy = 0.12 + 0.54 * np.exp(-((tx - 0.28) / 0.08) ** 2) + 0.44 * np.exp(-((tx - 0.72) / 0.07) ** 2)
    ax_w.axhspan(0.50, 1.0, color=TINT_3D_F, alpha=0.55)
    ax_w.axhline(0.50, color=ACCENT, lw=0.55, ls=":")
    ax_w.plot(tx, wy, color=ACCENT, lw=1.15)
    ax_w.set_xlim(0, 1)
    ax_w.set_ylim(0, 1.0)
    ax_w.text(0.50, 0.92, "Top 20% Q5", transform=ax_w.transAxes, fontsize=4.4,
              fontweight="bold", color=ACCENT, ha="center", va="top")
    ax.text(0.457, 0.614, "Within-sequence\nquintiles & bursts\n(unseen by trackers)",
            fontsize=4.6, color=INK2, ha="center", va="center", linespacing=1.20)

    # 2C: Relative Dose Profiling
    add_box(ax, 0.538, 0.564, 0.116, 0.354, fc=TINT_CARD, ec=ACCENT, lw=0.75, r=0.008, z=2)
    ax.text(0.596, 0.902, "Relative Dose\nProfiling", fontsize=5.35, fontweight="bold",
            color=ACCENT, ha="center", va="top", linespacing=1.12)
    ax_o = add_inset(fig, 0.545, 0.678, 0.102, 0.126, z=4, ec=LINE_LIGHT, lw=0.55)
    ax_o.set_facecolor("white")
    ax_o.set_xlim(0, 10)
    ax_o.set_ylim(0, 6)
    ax_o.add_patch(patches.Rectangle((0.8, 3.4), 2.9, 1.8, fill=False, ec=INK2, lw=0.75, ls="--"))
    ax_o.add_patch(patches.Rectangle((1.5, 3.4), 2.9, 1.8, fc=TINT_3D_F, ec=ACCENT, lw=0.85, alpha=0.85))
    ax_o.text(7.2, 4.3, "Overlap OK", fontsize=4.2, color=ACCENT, ha="center", va="center", fontweight="bold")
    ax_o.add_patch(patches.Rectangle((0.8, 0.8), 1.8, 1.5, fill=False, ec=INK2, lw=0.75, ls="--"))
    ax_o.add_patch(patches.Rectangle((3.4, 0.8), 1.8, 1.5, fc=TINT_3D_S, ec=ACCENT, lw=0.85, alpha=0.95))
    ax_o.text(7.5, 1.55, "IoU Drop", fontsize=4.2, color=INK, ha="center", va="center", fontweight="bold")
    ax.text(0.596, 0.614, "Shift / object size\nExplains 9x VisDrone\nvs. UAVDT gap",
            fontsize=4.6, color=INK2, ha="center", va="center", linespacing=1.20)

    # Strictly horizontal arrows between top sub-boxes
    add_straight_arrow(ax, 0.376, 0.741, 0.398, 0.741, lw=0.95, ms=5.3)
    add_straight_arrow(ax, 0.516, 0.741, 0.538, 0.741, lw=0.95, ms=5.3)

    # ======================================================================
    # COLUMN 2 BOTTOM: UNCERTAINTY-CALIBRATED CMC (x: 0.248..0.664, y: 0.018..0.486)
    # ======================================================================
    add_box(ax, 0.248, 0.018, 0.416, 0.468, fc=TINT_BG, ec=ACCENT, lw=0.95, r=0.012, z=1)
    ax.text(0.456, 0.455, "Uncertainty-Calibrated CMC (UC-CMC, Ours, <0.45 ms/frame)",
            fontsize=6.2, fontweight="bold", color=ACCENT, ha="center", va="center")

    # 2D: Sparse Optical Flow (SOF)
    add_box(ax, 0.258, 0.036, 0.118, 0.382, fc="white", ec=LINE_LIGHT, lw=0.75, r=0.008, z=2)
    ax.text(0.317, 0.404, "Sparse Optical\nFlow (SOF)", fontsize=5.35, fontweight="bold",
            color=INK, ha="center", va="top", linespacing=1.12)
    draw_3d_pyramid(ax, 0.274, 0.248, [(0.019, 0.136), (0.019, 0.102), (0.019, 0.072), (0.017, 0.046)],
                    gap=0.0038, dx=0.0055, dy=0.0085, z=4)
    ax.text(0.317, 0.106, "Pyramidal LK + RANSAC\n4-DOF similarity fit\n+ inlier geometry",
            fontsize=4.6, color=INK2, ha="center", va="center", linespacing=1.20)

    # 2E: Exact Similarity & PC Fallback
    add_box(ax, 0.398, 0.036, 0.118, 0.382, fc=TINT_CARD, ec=ACCENT, lw=0.75, r=0.008, z=2)
    ax.text(0.457, 0.404, "Exact Sim. Proj.\n& PC Fallback (Ours)", fontsize=5.2, fontweight="bold",
            color=ACCENT, ha="center", va="top", linespacing=1.12)
    ax_sim = add_inset(fig, 0.406, 0.178, 0.102, 0.134, z=4, ec=LINE_LIGHT, lw=0.55)
    ax_sim.set_facecolor("white")
    ax_sim.set_xlim(0, 10)
    ax_sim.set_ylim(0, 6.8)
    ax_sim.add_patch(patches.Rectangle((0.8, 3.75), 2.8, 2.2, fill=False, ec=INK2, lw=0.75, ls="--"))
    ax_sim.add_patch(Polygon([(1.3, 4.0), (3.3, 4.5), (2.9, 5.7), (0.9, 5.2)],
                             closed=True, fc=TINT_3D_F, ec=INK2, lw=0.65))
    ax_sim.text(6.9, 4.85, "AABB bloat\n(-22.9 pts)", fontsize=4.1, color=INK2,
                ha="center", va="center", linespacing=1.12)
    ax_sim.add_patch(patches.Rectangle((1.1, 0.85), 2.3, 1.75, fc=TINT_3D_S, ec=ACCENT, lw=0.95, alpha=0.85))
    ax_sim.text(6.9, 1.72, "Exact Sim.\n(preserved)", fontsize=4.15, color=ACCENT,
                fontweight="bold", ha="center", va="center", linespacing=1.12)
    ax.text(0.457, 0.106, "Prevents AABB bloat\nAuto-fallback to 2-DOF\nwhen SOF fails",
            fontsize=4.6, color=INK2, ha="center", va="center", linespacing=1.20)

    # 2F: Covariance & Lever-Arm Gate
    add_box(ax, 0.538, 0.036, 0.116, 0.382, fc=TINT_CARD, ec=ACCENT, lw=0.75, r=0.008, z=2)
    ax.text(0.596, 0.404, "Covariance & Lever-\nArm Gate (Ours)", fontsize=5.2, fontweight="bold",
            color=ACCENT, ha="center", va="top", linespacing=1.12)
    ax_gate = add_inset(fig, 0.545, 0.178, 0.102, 0.134, z=4, ec=LINE_LIGHT, lw=0.55)
    ax_gate.set_facecolor("white")
    ax_gate.set_xlim(0, 10)
    ax_gate.set_ylim(0, 7.2)
    ax_gate.scatter([1.7], [3.7], s=20, marker="*", color=ACCENT, zorder=5)
    ax_gate.plot([1.7, 7.5], [3.7, 2.9], color=LINE_LIGHT, lw=0.85, ls=":")
    ax_gate.add_patch(patches.Rectangle((2.9, 4.45), 1.4, 1.1, fc=TINT_3D_F, ec=ACCENT, lw=0.8))
    ax_gate.add_patch(patches.Rectangle((2.7, 4.25), 1.8, 1.5, fill=False, ec=ACCENT, lw=0.75, ls="--"))
    ax_gate.text(3.6, 6.45, "Center: tight", fontsize=4.1, color=ACCENT, ha="center", va="center", fontweight="bold")
    ax_gate.add_patch(patches.Rectangle((6.2, 1.75), 2.7, 2.35, fc=TINT_BG, ec=ACCENT, lw=0.85, ls="--"))
    ax_gate.add_patch(patches.Rectangle((6.85, 2.35), 1.4, 1.15, fc=TINT_3D_S, ec=ACCENT, lw=0.85))
    ax_gate.text(7.55, 0.78, "Edge: wider", fontsize=4.1, color=ACCENT, ha="center", va="center", fontweight="bold")
    ax.text(0.596, 0.106, "Spatial Kalman variance\n+ radial IoU margin\n(lossless at full rate)",
            fontsize=4.6, color=INK2, ha="center", va="center", linespacing=1.20)

    # Strictly horizontal arrows between bottom sub-boxes
    add_straight_arrow(ax, 0.376, 0.227, 0.398, 0.227, lw=0.95, ms=5.3)
    add_straight_arrow(ax, 0.516, 0.227, 0.538, 0.227, lw=0.95, ms=5.3)

    # ======================================================================
    # COLUMN 3 (RIGHT): 3D NETWORK MODULES, PAIRED BENCHMARK & AUDIT (x: 0.706..0.992)
    # ======================================================================
    add_box(ax, 0.706, 0.018, 0.286, 0.964, fc=TINT_BG, ec=ACCENT, lw=0.85, r=0.012, z=1)
    ax.text(0.849, 0.952, "Paired Benchmark & 3D Pose Audit",
            fontsize=6.3, fontweight="bold", color=ACCENT, ha="center", va="center")

    # 3A: Frozen Backbones & 3D Pose Corpus (y: 0.626..0.916)
    add_box(ax, 0.717, 0.626, 0.264, 0.290, fc="white", ec=LINE_LIGHT, lw=0.75, r=0.008, z=2)
    ax.text(0.849, 0.903, "Frozen Backbones & 3D Pose Corpus", fontsize=5.4, fontweight="bold",
            color=INK, ha="center", va="top")

    draw_3d_pyramid(ax, 0.728, 0.826, [(0.018, 0.062), (0.018, 0.048), (0.018, 0.036), (0.014, 0.026)],
                    gap=0.0035, dx=0.005, dy=0.008, z=4)
    ax.text(0.897, 0.830, "YOLO11l Detector\nShared detection cache", fontsize=4.8,
            color=INK, ha="center", va="center", linespacing=1.18)

    draw_3d_pyramid(ax, 0.728, 0.742, [(0.017, 0.052), (0.017, 0.044), (0.017, 0.036), (0.015, 0.028)],
                    gap=0.0035, dx=0.005, dy=0.008, z=4)
    ax.text(0.897, 0.746, "OSNet-x0.25 ReID\nShared appearance cache", fontsize=4.8,
            color=INK, ha="center", va="center", linespacing=1.18)

    draw_3d_pyramid(ax, 0.728, 0.662, [(0.020, 0.046), (0.020, 0.046), (0.020, 0.046)],
                    gap=0.005, dx=0.005, dy=0.008, z=4)
    ax.text(0.897, 0.666, "VGGT-1B 3D Poses (Ours)\n80 clips | 5,038 views", fontsize=4.75,
            color=ACCENT, fontweight="bold", ha="center", va="center", linespacing=1.18)

    # 3B: Zero-Leakage 10-Tracker Harness (y: 0.308..0.590)
    add_box(ax, 0.717, 0.308, 0.264, 0.282, fc="white", ec=LINE_LIGHT, lw=0.75, r=0.008, z=2)
    ax.text(0.849, 0.577, "Zero-Leakage 10-Tracker Harness", fontsize=5.4, fontweight="bold",
            color=INK, ha="center", va="top")
    trackers = [
        "ByteTrack", "OC-SORT", "BoT-SORT", "DeepOC", "Hybrid",
        "BoostTrk", "Strong", "OccluBst", "TrackTrack", "SFSORT",
    ]
    for idx, tname in enumerate(trackers):
        r_i, c_i = divmod(idx, 2)
        tx_i = 0.727 + c_i * 0.125
        ty_i = 0.508 - r_i * 0.0355
        add_box(ax, tx_i, ty_i, 0.119, 0.0285, fc=TINT_CARD if idx < 9 else TINT_BG,
                ec=LINE_LIGHT, lw=0.55, r=0.004, z=3)
        ax.text(tx_i + 0.0595, ty_i + 0.0142, tname, fontsize=4.7,
                color=ACCENT if idx < 9 else INK2, fontweight="bold",
                ha="center", va="center", zorder=4)
    ax.text(0.849, 0.329, "Controls: Q-scaling | Buffers | Val-only tuning",
            fontsize=4.55, color=INK2, ha="center", va="center")

    # 3C: Official TrackEval & Statistical Audit (y: 0.032..0.272)
    add_box(ax, 0.717, 0.032, 0.264, 0.240, fc=TINT_CARD, ec=ACCENT, lw=0.80, r=0.008, z=2)
    ax.text(0.849, 0.259, "Official TrackEval & Statistical Audit", fontsize=5.45, fontweight="bold",
            color=ACCENT, ha="center", va="top")
    audit_rows = [
        ("HOTA / DetA / AssA / MOTA / IDF1", True),
        ("Paired Wilcoxon–Holm & HL 95% CI", False),
        ("TOST Zero-Equivalence on UAVDT", False),
        ("51.4 HOTA (Val-Calibrated, Frozen)", True),
        ("Within 0.13 HOTA of Exact Oracle", True),
    ]
    for idx, (txt, is_b) in enumerate(audit_rows):
        ax.text(0.849, 0.213 - idx * 0.0395, txt, fontsize=4.9,
                color=ACCENT if is_b else INK, fontweight="bold" if is_b else "normal",
                ha="center", va="center", zorder=4)

    # Strictly vertical arrows inside Column 3 (3A -> 3B -> 3C, clean 0.036 gaps)
    add_straight_arrow(ax, 0.849, 0.626, 0.849, 0.590, lw=1.0, ms=5.5)
    add_straight_arrow(ax, 0.849, 0.308, 0.849, 0.272, lw=1.0, ms=5.5)

    # ======================================================================
    # STRICTLY ORTHOGONAL INTER-PANEL ARROWS (HORIZONTAL / VERTICAL ONLY)
    # ======================================================================
    # Gap 1: Col 1 (x=0.206) -> Col 2 (x=0.248)
    #   Solid trunk from UAV Video (y=0.748): straight into Col 2 Top + orthogonal drop into Col 2 Bottom
    add_straight_arrow(ax, 0.206, 0.748, 0.248, 0.748, ls="-", lw=1.05, z=9)
    add_ortho_arrow(ax, [(0.220, 0.748), (0.220, 0.345), (0.248, 0.345)], ls="-", lw=1.05, z=9)
    add_junction_dot(ax, 0.220, 0.748, z=11)

    #   Dashed trunk from Interventions (y=0.195): straight into Col 2 Bottom + orthogonal rise into Col 2 Top
    add_straight_arrow(ax, 0.206, 0.195, 0.248, 0.195, ls="--", lw=0.92, z=7)
    add_ortho_arrow(ax, [(0.234, 0.195), (0.234, 0.625), (0.248, 0.625)], ls="--", lw=0.92, z=7)
    add_junction_dot(ax, 0.234, 0.195, z=8)
    #   Clean white bridge halo where solid horizontal segment (y=0.345) crosses dashed vertical rail (x=0.234)
    ax.plot([0.229, 0.239], [0.345, 0.345], color="white", lw=3.0, solid_capstyle="butt", zorder=8)
    ax.plot([0.226, 0.241], [0.345, 0.345], color=ACCENT, lw=1.05, solid_capstyle="butt", zorder=9)

    # Gap between Col 2 Top (y=0.546) and Col 2 Bottom (y=0.486):
    #   Orthogonal fallback path: 2D Phase Correlation (cx=0.317) -> Exact Similarity & PC Fallback (cx=0.457)
    add_ortho_arrow(ax, [(0.317, 0.546), (0.317, 0.516), (0.457, 0.516), (0.457, 0.486)],
                    ls="--", lw=0.95, z=9, ms=5.5)

    # Gap 2: Col 2 (x=0.664) -> Col 3 (x=0.706)
    #   Dashed orthogonal path: Ego-Motion Measurement (y=0.741) -> TrackEval & Statistical Audit (y=0.152)
    add_ortho_arrow(ax, [(0.664, 0.741), (0.685, 0.741), (0.685, 0.152), (0.706, 0.152)],
                    ls=":", lw=1.05, z=7, ms=5.8)
    #   Solid straight horizontal arrow: UC-CMC (y=0.388) -> 10-Tracker Harness (y=0.388), with clean halo over vertical rail
    add_straight_arrow(ax, 0.664, 0.388, 0.706, 0.388, ls="-", lw=1.10, z=9, ms=6.0, halo=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=600, bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)
    print("WROTE", OUT)


if __name__ == "__main__":
    main()
