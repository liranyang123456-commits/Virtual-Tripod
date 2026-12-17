#!/usr/bin/env python3
"""Render Fig. 2: Minimalist IJCV Architecture Diagram (160 mm double-column).

Design principles:
  - Strictly monochrome single light-tint palette (soft academic ice-blue + white/slate)
  - Uniform-curvature smooth curved arrows cleanly anchored to outer panel edges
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

CURVE_RAD = 0.15


def add_box(ax, x, y, w, h, fc="white", ec=LINE_LIGHT, lw=0.8, ls="-", r=0.010, z=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
    )
    ax.add_patch(p)
    return p


def add_arrow(ax, x1, y1, x2, y2, rad=0.0, ls="-", lw=0.95, color=ACCENT, z=8, ms=6.2):
    conn = f"arc3,rad={rad}" if abs(rad) > 1e-6 else "arc3,rad=0"
    a = FancyArrowPatch(
        (x1, y1), (x2, y2),
        connectionstyle=conn,
        arrowstyle=f"-|>,head_length={ms*0.62},head_width={ms*0.34}",
        color=color, linewidth=lw, linestyle=ls, zorder=z,
        shrinkA=0.8, shrinkB=0.8,
    )
    ax.add_patch(a)
    return a


def draw_3d_cuboid(ax, x, y, w, h, dx=0.008, dy=0.012,
                   fc_f=TINT_3D_F, fc_t=TINT_3D_T, fc_s=TINT_3D_S,
                   ec=ACCENT, lw=0.55, z=4):
    front = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
    top   = [(x, y + h), (x + w, y + h), (x + w + dx, y + h + dy), (x + dx, y + h + dy)]
    side  = [(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w, y + h)]
    ax.add_patch(Polygon(front, closed=True, fc=fc_f, ec=ec, lw=lw, zorder=z))
    ax.add_patch(Polygon(top,   closed=True, fc=fc_t, ec=ec, lw=lw, zorder=z))
    ax.add_patch(Polygon(side,  closed=True, fc=fc_s, ec=ec, lw=lw, zorder=z))


def draw_3d_pyramid(ax, x0, yc, layers, gap=0.004, dx=0.006, dy=0.009, z=4):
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

    fig = plt.figure(figsize=(6.30, 3.45), dpi=600, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # ======================================================================
    # COLUMN 1 (LEFT): AERIAL INPUT & CAUSAL INTERVENTIONS
    # ======================================================================
    add_box(ax, 0.008, 0.018, 0.204, 0.964, fc=TINT_BG, ec=LINE_LIGHT, lw=0.85, r=0.012, z=1)
    ax.text(0.110, 0.962, "Aerial Input & Interventions", fontsize=6.4, fontweight="bold",
            color=ACCENT, ha="center", va="top")

    # Consecutive aerial frame pair
    add_box(ax, 0.018, 0.562, 0.184, 0.368, fc="white", ec=LINE_LIGHT, lw=0.75, r=0.009, z=2)
    ax.text(0.110, 0.916, "Uncompensated UAV Video", fontsize=5.7, fontweight="bold",
            color=INK, ha="center", va="top")
    ax_p = add_inset(fig, 0.027, 0.720, 0.132, 0.152, z=3, ec=LINE_LIGHT, lw=0.6)
    ax_p.imshow(im_prev[120:700, 140:1120])
    ax_p.text(0.06, 0.90, "t-1", transform=ax_p.transAxes, fontsize=4.9, fontweight="bold",
              color="white", va="top", bbox=dict(boxstyle="round,pad=0.12", fc=ACCENT, alpha=0.85, ec="none"))
    ax_c = add_inset(fig, 0.054, 0.654, 0.140, 0.160, z=4, ec=ACCENT, lw=0.85)
    ax_c.imshow(im_curr[120:700, 140:1120])
    ax_c.text(0.06, 0.90, "t", transform=ax_c.transAxes, fontsize=4.9, fontweight="bold",
              color="white", va="top", bbox=dict(boxstyle="round,pad=0.12", fc=ACCENT, alpha=0.85, ec="none"))
    ax_c.annotate("", xy=(0.74, 0.25), xytext=(0.74, 0.65), xycoords="axes fraction",
                  arrowprops=dict(arrowstyle="-|>", color="white", lw=1.1, mutation_scale=5.8))
    ax.text(0.110, 0.608, "Platform shift couples ego-motion\nwith target motion (pose-free)",
            fontsize=4.85, color=INK2, ha="center", va="center", linespacing=1.18)

    # Controlled Causal Interventions (clean descriptive titles, no I1/I2/I3)
    add_box(ax, 0.018, 0.032, 0.184, 0.506, fc="white", ec=ACCENT, lw=0.75, ls="--", r=0.009, z=2)
    ax.text(0.110, 0.523, "Controlled Interventions", fontsize=5.75, fontweight="bold",
            color=ACCENT, ha="center", va="top")

    interventions = [
        (0.362, "Frame Subsampling",      "Keep every 1x / 2x / 4x / 8x frame\nScales inter-frame camera jump"),
        (0.202, "Virtual-Camera Warp",    "In-bounds 0.72x roll & pan viewport\nProvides exact Oracle ceiling"),
        (0.044, "Warp Rotation Noise",    "Controlled 0.05–4.0 deg jitter\nProbes peripheral lever-arm drift"),
    ]
    for iy, ititle, idesc in interventions:
        add_box(ax, 0.027, iy, 0.166, 0.140, fc=TINT_CARD, ec=LINE_LIGHT, lw=0.65, r=0.007, z=3)
        ax.text(0.110, iy + 0.123, ititle, fontsize=5.35, fontweight="bold",
                color=ACCENT, ha="center", va="top", zorder=4)
        ax.text(0.110, iy + 0.052, idesc, fontsize=4.75, color=INK2,
                ha="center", va="center", linespacing=1.22, zorder=4)

    # ======================================================================
    # COLUMN 2 TOP: POSE-FREE EGO-MOTION MEASUREMENT
    # ======================================================================
    add_box(ax, 0.246, 0.542, 0.418, 0.440, fc=TINT_BG, ec=ACCENT, lw=0.85, r=0.012, z=1)
    ax.text(0.455, 0.952, "Pose-Free Ego-Motion Measurement",
            fontsize=6.4, fontweight="bold", color=ACCENT, ha="center", va="center")

    # 3D Spectral FFT Block
    add_box(ax, 0.256, 0.560, 0.124, 0.356, fc="white", ec=LINE_LIGHT, lw=0.75, r=0.008, z=2)
    ax.text(0.318, 0.900, "2D Phase\nCorrelation", fontsize=5.4, fontweight="bold",
            color=INK, ha="center", va="top", linespacing=1.12)
    draw_3d_cuboid(ax, 0.276, 0.678, 0.026, 0.112, dx=0.007, dy=0.012, z=4)
    draw_3d_cuboid(ax, 0.306, 0.678, 0.026, 0.112, dx=0.007, dy=0.012, z=5)
    draw_3d_cuboid(ax, 0.336, 0.698, 0.020, 0.072, dx=0.006, dy=0.010, fc_f=ACCENT, fc_t=TINT_3D_S, fc_s=INK, z=6)
    ax.text(0.318, 0.610, "Even-DFT FFT peak\nGlobal 2-DOF shift\n(no IMU / no pose)",
            fontsize=4.7, color=INK2, ha="center", va="center", linespacing=1.20)

    # Ego-Motion Dose & Transient
    add_box(ax, 0.395, 0.560, 0.124, 0.356, fc="white", ec=LINE_LIGHT, lw=0.75, r=0.008, z=2)
    ax.text(0.457, 0.900, "Dose &\nTransient", fontsize=5.4, fontweight="bold",
            color=INK, ha="center", va="top", linespacing=1.12)
    ax_w = add_inset(fig, 0.404, 0.676, 0.106, 0.128, z=4, ec=LINE_LIGHT, lw=0.55)
    ax_w.set_facecolor(TINT_BG)
    tx = np.linspace(0, 1, 80)
    wy = 0.12 + 0.54 * np.exp(-((tx - 0.28) / 0.08) ** 2) + 0.44 * np.exp(-((tx - 0.72) / 0.07) ** 2)
    ax_w.axhspan(0.50, 1.0, color=TINT_3D_F, alpha=0.55)
    ax_w.axhline(0.50, color=ACCENT, lw=0.55, ls=":")
    ax_w.plot(tx, wy, color=ACCENT, lw=1.15)
    ax_w.set_xlim(0, 1)
    ax_w.set_ylim(0, 1.0)
    ax_w.text(0.50, 0.92, "Top 20% Q5", transform=ax_w.transAxes, fontsize=4.45,
              fontweight="bold", color=ACCENT, ha="center", va="top")
    ax.text(0.457, 0.610, "Within-sequence\nquintiles & bursts\n(unseen by trackers)",
            fontsize=4.7, color=INK2, ha="center", va="center", linespacing=1.20)

    # Scale-Normalized Relative Dose
    add_box(ax, 0.532, 0.560, 0.122, 0.356, fc=TINT_CARD, ec=ACCENT, lw=0.75, r=0.008, z=2)
    ax.text(0.593, 0.900, "Relative Dose\nProfiling", fontsize=5.4, fontweight="bold",
            color=ACCENT, ha="center", va="top", linespacing=1.12)
    ax_o = add_inset(fig, 0.540, 0.676, 0.106, 0.128, z=4, ec=LINE_LIGHT, lw=0.55)
    ax_o.set_facecolor("white")
    ax_o.set_xlim(0, 10)
    ax_o.set_ylim(0, 6)
    ax_o.add_patch(patches.Rectangle((0.8, 3.4), 2.9, 1.8, fill=False, ec=INK2, lw=0.75, ls="--"))
    ax_o.add_patch(patches.Rectangle((1.5, 3.4), 2.9, 1.8, fc=TINT_3D_F, ec=ACCENT, lw=0.85, alpha=0.85))
    ax_o.text(7.2, 4.3, "Overlap OK", fontsize=4.25, color=ACCENT, ha="center", va="center", fontweight="bold")
    ax_o.add_patch(patches.Rectangle((0.8, 0.8), 1.8, 1.5, fill=False, ec=INK2, lw=0.75, ls="--"))
    ax_o.add_patch(patches.Rectangle((3.4, 0.8), 1.8, 1.5, fc=TINT_3D_S, ec=ACCENT, lw=0.85, alpha=0.95))
    ax_o.text(7.5, 1.55, "IoU Drop", fontsize=4.25, color=INK, ha="center", va="center", fontweight="bold")
    ax.text(0.593, 0.610, "Shift / object size\nExplains 9x VisDrone\nvs. UAVDT gap",
            fontsize=4.7, color=INK2, ha="center", va="center", linespacing=1.20)

    add_arrow(ax, 0.380, 0.738, 0.395, 0.738, rad=0.0, lw=0.9, ms=5.2)
    add_arrow(ax, 0.519, 0.738, 0.532, 0.738, rad=0.0, lw=0.9, ms=5.2)

    # ======================================================================
    # COLUMN 2 BOTTOM: UNCERTAINTY-CALIBRATED CMC (UC-CMC)
    # ======================================================================
    add_box(ax, 0.246, 0.018, 0.418, 0.470, fc=TINT_BG, ec=ACCENT, lw=0.95, r=0.012, z=1)
    ax.text(0.455, 0.457, "Uncertainty-Calibrated CMC (UC-CMC, <0.45 ms/frame)",
            fontsize=6.35, fontweight="bold", color=ACCENT, ha="center", va="center")

    # Multi-Scale Sparse Optical Flow (3D Pyramid)
    add_box(ax, 0.256, 0.036, 0.124, 0.384, fc="white", ec=LINE_LIGHT, lw=0.75, r=0.008, z=2)
    ax.text(0.318, 0.406, "Sparse Optical\nFlow (SOF)", fontsize=5.4, fontweight="bold",
            color=INK, ha="center", va="top", linespacing=1.12)
    draw_3d_pyramid(ax, 0.273, 0.248, [(0.020, 0.138), (0.020, 0.104), (0.020, 0.074), (0.018, 0.048)],
                    gap=0.004, dx=0.006, dy=0.009, z=4)
    ax.text(0.318, 0.106, "Pyramidal LK + RANSAC\n4-DOF similarity fit\n+ inlier geometry",
            fontsize=4.7, color=INK2, ha="center", va="center", linespacing=1.20)

    # Shape-Preserving Projection & Failure Fallback
    add_box(ax, 0.395, 0.036, 0.124, 0.384, fc=TINT_CARD, ec=ACCENT, lw=0.75, r=0.008, z=2)
    ax.text(0.457, 0.406, "Exact Similarity\n& PC Fallback", fontsize=5.4, fontweight="bold",
            color=ACCENT, ha="center", va="top", linespacing=1.12)
    ax_sim = add_inset(fig, 0.404, 0.178, 0.106, 0.136, z=4, ec=LINE_LIGHT, lw=0.55)
    ax_sim.set_facecolor("white")
    ax_sim.set_xlim(0, 10)
    ax_sim.set_ylim(0, 6.8)
    ax_sim.add_patch(patches.Rectangle((0.8, 3.75), 2.8, 2.2, fill=False, ec=INK2, lw=0.75, ls="--"))
    ax_sim.add_patch(Polygon([(1.3, 4.0), (3.3, 4.5), (2.9, 5.7), (0.9, 5.2)],
                             closed=True, fc=TINT_3D_F, ec=INK2, lw=0.65))
    ax_sim.text(6.9, 4.85, "AABB bloat\n(-22.9 pts)", fontsize=4.15, color=INK2,
                ha="center", va="center", linespacing=1.12)
    ax_sim.add_patch(patches.Rectangle((1.1, 0.85), 2.3, 1.75, fc=TINT_3D_S, ec=ACCENT, lw=0.95, alpha=0.85))
    ax_sim.text(6.9, 1.72, "Exact Sim.\n(preserved)", fontsize=4.2, color=ACCENT,
                fontweight="bold", ha="center", va="center", linespacing=1.12)
    ax.text(0.457, 0.106, "Prevents AABB bloat\nAuto-fallback to 2-DOF\nwhen SOF fails",
            fontsize=4.7, color=INK2, ha="center", va="center", linespacing=1.20)

    # Covariance Propagation & Lever-Arm Gate
    add_box(ax, 0.532, 0.036, 0.122, 0.384, fc=TINT_CARD, ec=ACCENT, lw=0.75, r=0.008, z=2)
    ax.text(0.593, 0.406, "Covariance &\nLever-Arm Gate", fontsize=5.4, fontweight="bold",
            color=ACCENT, ha="center", va="top", linespacing=1.12)
    ax_gate = add_inset(fig, 0.540, 0.178, 0.106, 0.136, z=4, ec=LINE_LIGHT, lw=0.55)
    ax_gate.set_facecolor("white")
    ax_gate.set_xlim(0, 10)
    ax_gate.set_ylim(0, 7.2)
    ax_gate.scatter([1.7], [3.7], s=20, marker="*", color=ACCENT, zorder=5)
    ax_gate.plot([1.7, 7.5], [3.7, 2.9], color=LINE_LIGHT, lw=0.85, ls=":")
    ax_gate.add_patch(patches.Rectangle((2.9, 4.45), 1.4, 1.1, fc=TINT_3D_F, ec=ACCENT, lw=0.8))
    ax_gate.add_patch(patches.Rectangle((2.7, 4.25), 1.8, 1.5, fill=False, ec=ACCENT, lw=0.75, ls="--"))
    ax_gate.text(3.6, 6.45, "Center: tight", fontsize=4.15, color=ACCENT, ha="center", va="center", fontweight="bold")
    ax_gate.add_patch(patches.Rectangle((6.2, 1.75), 2.7, 2.35, fc=TINT_BG, ec=ACCENT, lw=0.85, ls="--"))
    ax_gate.add_patch(patches.Rectangle((6.85, 2.35), 1.4, 1.15, fc=TINT_3D_S, ec=ACCENT, lw=0.85))
    ax_gate.text(7.55, 0.78, "Edge: wider", fontsize=4.15, color=ACCENT, ha="center", va="center", fontweight="bold")
    ax.text(0.593, 0.106, "Spatial Kalman variance\n+ radial IoU margin\n(lossless at full rate)",
            fontsize=4.7, color=INK2, ha="center", va="center", linespacing=1.20)

    add_arrow(ax, 0.380, 0.228, 0.395, 0.228, rad=0.0, lw=0.9, ms=5.2)
    add_arrow(ax, 0.519, 0.228, 0.532, 0.228, rad=0.0, lw=0.9, ms=5.2)

    # ======================================================================
    # COLUMN 3 (RIGHT): 3D NETWORK MODULES, PAIRED BENCHMARK & AUDIT
    # ======================================================================
    add_box(ax, 0.702, 0.018, 0.290, 0.964, fc=TINT_BG, ec=ACCENT, lw=0.85, r=0.012, z=1)
    ax.text(0.847, 0.952, "Paired Benchmark & 3D Pose Audit",
            fontsize=6.35, fontweight="bold", color=ACCENT, ha="center", va="center")

    # Standard 3D Neural Network Modules (YOLO11l + OSNet + VGGT-1B)
    add_box(ax, 0.713, 0.618, 0.268, 0.298, fc="white", ec=LINE_LIGHT, lw=0.75, r=0.008, z=2)
    ax.text(0.847, 0.902, "Frozen Backbones & 3D Pose Corpus", fontsize=5.45, fontweight="bold",
            color=INK, ha="center", va="top")

    draw_3d_pyramid(ax, 0.725, 0.822, [(0.018, 0.064), (0.018, 0.050), (0.018, 0.038), (0.014, 0.028)],
                    gap=0.0035, dx=0.005, dy=0.008, z=4)
    ax.text(0.896, 0.826, "YOLO11l Detector\nShared detection cache", fontsize=4.85,
            color=INK, ha="center", va="center", linespacing=1.18)

    draw_3d_pyramid(ax, 0.725, 0.736, [(0.017, 0.054), (0.017, 0.046), (0.017, 0.038), (0.015, 0.030)],
                    gap=0.0035, dx=0.005, dy=0.008, z=4)
    ax.text(0.896, 0.740, "OSNet-x0.25 ReID\nShared appearance cache", fontsize=4.85,
            color=INK, ha="center", va="center", linespacing=1.18)

    draw_3d_pyramid(ax, 0.725, 0.654, [(0.020, 0.048), (0.020, 0.048), (0.020, 0.048)],
                    gap=0.005, dx=0.005, dy=0.008, z=4)
    ax.text(0.896, 0.658, "VGGT-1B Pose Net\n80 clips | 5,038 3D views", fontsize=4.85,
            color=ACCENT, fontweight="bold", ha="center", va="center", linespacing=1.18)

    # 10-Tracker Paired Matrix & Controls
    add_box(ax, 0.713, 0.304, 0.268, 0.286, fc="white", ec=LINE_LIGHT, lw=0.75, r=0.008, z=2)
    ax.text(0.847, 0.576, "Zero-Leakage 10-Tracker Harness", fontsize=5.45, fontweight="bold",
            color=INK, ha="center", va="top")
    trackers = [
        "ByteTrack", "OC-SORT", "BoT-SORT", "DeepOC", "Hybrid",
        "BoostTrk", "Strong", "OccluBst", "TrackTrack", "SFSORT",
    ]
    for idx, tname in enumerate(trackers):
        r_i, c_i = divmod(idx, 2)
        tx_i = 0.723 + c_i * 0.127
        ty_i = 0.506 - r_i * 0.036
        add_box(ax, tx_i, ty_i, 0.121, 0.029, fc=TINT_CARD if idx < 9 else TINT_BG,
                ec=LINE_LIGHT, lw=0.55, r=0.004, z=3)
        ax.text(tx_i + 0.0605, ty_i + 0.0145, tname, fontsize=4.75,
                color=ACCENT if idx < 9 else INK2, fontweight="bold",
                ha="center", va="center", zorder=4)
    ax.text(0.847, 0.326, "Controls: Q-scaling | Buffers | Val-only tuning",
            fontsize=4.6, color=INK2, ha="center", va="center")

    # Official TrackEval & Statistical Audit
    add_box(ax, 0.713, 0.032, 0.268, 0.242, fc=TINT_CARD, ec=ACCENT, lw=0.80, r=0.008, z=2)
    ax.text(0.847, 0.260, "Official TrackEval & Statistical Audit", fontsize=5.5, fontweight="bold",
            color=ACCENT, ha="center", va="top")
    audit_rows = [
        ("HOTA / DetA / AssA / MOTA / IDF1", True),
        ("Paired Wilcoxon–Holm & HL 95% CI", False),
        ("TOST Zero-Equivalence on UAVDT", False),
        ("51.4 HOTA (Val-Calibrated, Frozen)", True),
        ("Within 0.13 HOTA of Exact Oracle", True),
    ]
    for idx, (txt, is_b) in enumerate(audit_rows):
        ax.text(0.847, 0.214 - idx * 0.040, txt, fontsize=4.95,
                color=ACCENT if is_b else INK, fontweight="bold" if is_b else "normal",
                ha="center", va="center", zorder=4)

    # ======================================================================
    # UNIFORM-CURVATURE CURVED ARROWS (|rad| = 0.15), CLEANLY OUTER-ANCHORED
    # ======================================================================
    add_arrow(ax, 0.212, 0.785, 0.246, 0.785, rad=-CURVE_RAD, lw=1.05)
    add_arrow(ax, 0.212, 0.680, 0.246, 0.375, rad=CURVE_RAD,  lw=1.05)
    add_arrow(ax, 0.212, 0.390, 0.246, 0.620, rad=-CURVE_RAD, ls="--", lw=0.90)
    add_arrow(ax, 0.212, 0.205, 0.246, 0.180, rad=CURVE_RAD,  ls="--", lw=0.90)

    # 2D PC -> Exact Sim & PC Fallback
    add_arrow(ax, 0.335, 0.542, 0.450, 0.488, rad=-CURVE_RAD, ls="--", lw=0.90, ms=5.8)

    # Column 2 -> Column 3
    add_arrow(ax, 0.664, 0.705, 0.702, 0.185, rad=-0.04, ls=":", lw=0.95)
    add_arrow(ax, 0.664, 0.295, 0.702, 0.445, rad=-CURVE_RAD, lw=1.10)

    # Vertical flow inside Column 3
    add_arrow(ax, 0.847, 0.618, 0.847, 0.590, rad=0.0, lw=1.0, ms=5.6)
    add_arrow(ax, 0.847, 0.304, 0.847, 0.274, rad=0.0, lw=1.0, ms=5.6)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=600, bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)
    print("WROTE", OUT)


if __name__ == "__main__":
    main()
