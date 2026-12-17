#!/usr/bin/env python3
"""Render Fig. 2: Formula-free Nature/IJCV Hybrid Framework & Problem-Solution Diagram.

Combines clean vector architecture, explicit C1-C4 contribution badges, and rich
real-data visual renderings without algebraic clutter:
  - Problem Scene: Banking UAV frustum + real VisDrone maneuver frame showing 15.8 px
    background shift, lagging uncompensated prior, and ID-switch mechanism
  - Causal Interventions I1 (frame-stride filmstrip), I2 (real 0.72x tilted viewport),
    and I3 (angular roll-jitter fan)
  - C1: Real 2D FFT cross-power peak, sequence shift/burst profile, scale-normalized
    overlap rendering
  - C2: Real SOF LK inliers + radial uncertainty contours, naive corner AABB bloating
    vs. shape-preserving similarity update, and lever-arm adaptive gating
  - C3 & C4: 80-clip 3D pose verification frustums + shared YOLO11l/OSNet cache,
    10-tracker paired matrix, and statistical/Oracle ceiling verification

Output: paper/figs/fig_framework.png (600 DPI, tuned for svjour3 122 mm width).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Wedge
import matplotlib.patheffects as pe
import numpy as np

import ijcv_style as S

VIS = S.VIS
OUT = S.OUT / "fig_framework.png"


def add_card(ax, x, y, w, h, fc="white", ec=S.BORDER, lw=0.75, ls="-", r=0.012, z=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
    )
    ax.add_patch(p)
    return p


def add_badge(ax, x, y, w, h, text, bg=S.TEAL, fg="white", fs=5.8, z=5):
    add_card(ax, x, y, w, h, fc=bg, ec="none", lw=0, r=0.006, z=z)
    ax.text(x + w / 2.0, y + h / 2.0, text, fontsize=fs, fontweight="bold",
            color=fg, ha="center", va="center", zorder=z + 1)


def add_arrow(ax, x1, y1, x2, y2, color=S.NAVY, lw=1.0, ls="-", rad=0.0, z=6, ms=7.2):
    a = FancyArrowPatch(
        (x1, y1), (x2, y2),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle=f"-|>,head_length={ms*0.55},head_width={ms*0.32}",
        color=color, linewidth=lw, linestyle=ls, zorder=z,
        shrinkA=1.2, shrinkB=1.2,
    )
    ax.add_patch(a)
    return a


def add_inset(fig, x, y, w, h, z=4, ec="#94A3B8", lw=0.55):
    ax = fig.add_axes([x, y, w, h], zorder=z)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(lw)
        sp.set_edgecolor(ec)
    return ax


def draw_drone_icon(ax, cx, cy, scale=1.0, tilt_deg=-14.0, color="#F8FAFC"):
    """Draw a crisp stylized banking quadrotor silhouette + camera pod."""
    th = math.radians(tilt_deg)
    ct, st = math.cos(th), math.sin(th)

    def rot(px, py):
        return cx + scale * (px * ct - py * st), cy + scale * (px * st + py * ct)

    # Cross arms
    x1, y1 = rot(-26, 0)
    x2, y2 = rot(26, 0)
    ax.plot([x1, x2], [y1, y2], color=color, lw=1.5, solid_capstyle="round", zorder=9)
    # Rotor masts & blades
    for side in (-24, -12, 12, 24):
        mx, my = rot(side, 0)
        tx, ty = rot(side, -5.5)
        ax.plot([mx, tx], [my, ty], color=color, lw=1.0, zorder=9)
        rx1, ry1 = rot(side - 6.5, -5.8)
        rx2, ry2 = rot(side + 6.5, -5.8)
        ax.plot([rx1, rx2], [ry1, ry2], color="#38BDF8", lw=1.25, zorder=10)
    # Body & gimbal pod
    body = [rot(-9, -2.5), rot(9, -2.5), rot(7, 3.0), rot(-7, 3.0)]
    ax.add_patch(Polygon(body, closed=True, fc=color, ec=S.NAVY, lw=0.6, zorder=10))
    gx, gy = rot(0, 5.2)
    ax.scatter([gx], [gy], s=14, color="#F59E0B", edgecolors="black", lw=0.45, zorder=11)
    return gx, gy


def main():
    f2 = np.load(VIS / "f2_data.npz")
    i2 = np.load(VIS / "f2_i2.npz")
    meta1a = json.loads((VIS / "fig1a_meta.json").read_text(encoding="utf-8"))
    im_prev = cv2.cvtColor(cv2.imread(str(VIS / "f2_prev.jpg")), cv2.COLOR_BGR2RGB)
    im_curr = cv2.cvtColor(cv2.imread(str(VIS / "f2_curr.jpg")), cv2.COLOR_BGR2RGB)
    im_calm = cv2.cvtColor(cv2.imread(str(VIS / "f2_calm.jpg")), cv2.COLOR_BGR2RGB)
    H_im, W_im = im_curr.shape[:2]

    fig = plt.figure(figsize=(7.15, 5.25), dpi=600, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    stroke = [pe.withStroke(linewidth=1.5, foreground="black")]

    # ======================================================================
    # TOP HEADER & SEMANTIC PALETTE STRIP
    # ======================================================================
    add_card(ax, 0.012, 0.940, 0.976, 0.048, fc="#F8FAFC", ec="#CBD5E1", lw=0.65, r=0.009, z=1)
    ax.text(0.022, 0.964, "Virtual Tripod Architecture", fontsize=8.4, fontweight="bold",
            color=S.NAVY, va="center", ha="left")
    leg_items = [
        (0.285, S.VERM_BG,  S.VERM,  "-",  "Motion Hazard / No CMC"),
        (0.478, S.BLUE_BG,  S.BLUE,  "-",  "Standard SOF"),
        (0.608, S.TEAL_BG,  S.TEAL,  "-",  "Ours (C1–C4)"),
        (0.742, S.AMBER_BG, S.AMBER, "--", "Interventions (I1–I3)"),
        (0.900, "#E2E8F0",  S.NAVY,  "-",  "Oracle / Audit"),
    ]
    for lx, lfc, lec, lls, ltxt in leg_items:
        add_card(ax, lx, 0.954, 0.016, 0.020, fc=lfc, ec=lec, lw=0.85, ls=lls, r=0.003, z=3)
        ax.text(lx + 0.020, 0.964, ltxt, fontsize=5.65, color=S.INK, va="center", ha="left",
                fontweight="bold" if lec in (S.TEAL, S.VERM) else "normal")

    # ======================================================================
    # LEFT COLUMN: AERIAL PROBLEM SCENE & CAUSAL INTERVENTIONS (I1 - I3)
    # ======================================================================
    add_card(ax, 0.012, 0.016, 0.208, 0.912, fc="#FAFBFD", ec="#CBD5E1", lw=0.75, r=0.012, z=1)
    ax.text(0.116, 0.915, "Problem Scene &\nCausal Interventions", fontsize=7.0, fontweight="bold",
            color=S.NAVY, ha="center", va="top", linespacing=1.12)

    # --- Top Card: Real Problem Scene Rendering (UAV Maneuver Coupling) ---
    add_card(ax, 0.021, 0.592, 0.190, 0.282, fc=S.VERM_BG, ec=S.VERM, lw=0.90, r=0.010, z=2)
    ax.text(0.116, 0.865, "Problem: Ego-Motion Coupling", fontsize=6.1, fontweight="bold",
            color=S.VERM, ha="center", va="top")
    ax_prob = add_inset(fig, 0.029, 0.632, 0.174, 0.212, z=3, ec=S.VERM, lw=0.75)
    # Crop around real moving cars in frame 138
    g0 = str(meta1a["show"][0])
    b_prior = np.asarray(meta1a["off_prev"][g0][1], float)
    b_curr = np.asarray(meta1a["off_curr"][g0][1], float)
    ccx, ccy = (b_curr[0] + b_curr[2]) / 2.0, (b_curr[1] + b_curr[3]) / 2.0
    pw, ph = 320, 250
    px1 = int(np.clip(ccx - pw * 0.50, 0, W_im - pw))
    py1 = int(np.clip(ccy - ph * 0.62, 0, H_im - ph))
    crop_prob = im_curr[py1:py1 + ph, px1:px1 + pw].copy()
    # Subtle top sky gradient band so the banking UAV & frustum render clearly
    grad = np.linspace(0.22, 1.0, 78)[:, None, None]
    crop_prob[:78] = (crop_prob[:78] * grad + np.array([15, 23, 42]) * (1.0 - grad)).astype(np.uint8)
    ax_prob.imshow(crop_prob)
    ax_prob.set_xlim(0, pw)
    ax_prob.set_ylim(ph, 0)
    # Banking UAV silhouette & viewing frustum cone
    gx, gy = draw_drone_icon(ax_prob, 58, 28, scale=0.88, tilt_deg=-15.0)
    frustum = Polygon([(gx, gy), (14, ph - 8), (pw - 10, ph - 22)], closed=True,
                      fc="#38BDF8", alpha=0.09, ec="#38BDF8", lw=0.65, ls="--", zorder=4)
    ax_prob.add_patch(frustum)
    ax_prob.annotate("", xy=(114, 18), xytext=(78, 30),
                     arrowprops=dict(arrowstyle="->", color="#FDE047", lw=1.0, connectionstyle="arc3,rad=-0.35"),
                     zorder=11)
    ax_prob.text(118, 22, "UAV pan/roll\n15.8 px jump", fontsize=4.8, fontweight="bold",
                 color="#FDE047", va="center", ha="left", linespacing=1.08, path_effects=stroke, zorder=11)
    # Lagging uncompensated box vs true target box
    ax_prob.add_patch(patches.Rectangle(
        (b_prior[0] - px1, b_prior[1] - py1), b_prior[2] - b_prior[0], b_prior[3] - b_prior[1],
        fill=False, ec="#FB7185", lw=1.15, ls="--", zorder=7))
    ax_prob.add_patch(patches.Rectangle(
        (b_curr[0] - px1, b_curr[1] - py1), b_curr[2] - b_curr[0], b_curr[3] - b_curr[1],
        fill=False, ec="#2DD4BF", lw=1.35, zorder=8))
    ax_prob.annotate("", xy=((b_curr[0] + b_curr[2]) / 2 - px1, (b_curr[1] + b_curr[3]) / 2 - py1),
                     xytext=((b_prior[0] + b_prior[2]) / 2 - px1, (b_prior[1] + b_prior[3]) / 2 - py1),
                     arrowprops=dict(arrowstyle="-|>", color="#FDE047", lw=1.1, mutation_scale=6.5), zorder=9)
    ax_prob.text(8, ph - 10, "Dashed: lagging prior → ID switch", fontsize=4.65, fontweight="bold",
                 color="#FFE4E6", va="bottom", ha="left",
                 bbox=dict(boxstyle="round,pad=0.15", fc="#881337", alpha=0.86, ec="none"), zorder=11)
    ax.text(0.116, 0.598, "Background shift breaks IoU association", fontsize=5.15,
            color=S.INK2, ha="center", va="bottom")

    # --- Card I1: Low-Rate Frame Stride ---
    add_card(ax, 0.021, 0.432, 0.190, 0.144, fc=S.AMBER_BG, ec=S.AMBER, lw=0.85, ls="--", r=0.010, z=2)
    ax.text(0.029, 0.568, "I1: Temporal Frame Stride", fontsize=6.0, fontweight="bold", color="#9A5B0B", va="top")
    cadence = [("30 Hz (1x)", 1, 0.528), ("15 Hz (2x)", 2, 0.504), ("7.5 Hz (4x)", 4, 0.480), ("3.8 Hz (8x)", 8, 0.456)]
    for lbl_c, k_val, yy in cadence:
        ax.text(0.029, yy + 0.006, lbl_c, fontsize=4.9, color=S.INK, va="center", fontweight="bold")
        for f_i in range(9):
            keep = (f_i % k_val == 0)
            fc_b = S.AMBER if keep else "#E2E8F0"
            add_card(ax, 0.094 + f_i * 0.0122, yy, 0.0092, 0.0125, fc=fc_b, ec="none", lw=0, r=0.002, z=3)
    ax.text(0.116, 0.437, "Low frame rate enlarges camera jumps", fontsize=5.0, color=S.INK2, ha="center", va="bottom")

    # --- Card I2: Virtual-Camera Roll & Shift (Oracle) ---
    add_card(ax, 0.021, 0.206, 0.190, 0.210, fc=S.AMBER_BG, ec=S.AMBER, lw=0.85, ls="--", r=0.010, z=2)
    ax.text(0.029, 0.408, "I2: Virtual-Camera Roll & Pan", fontsize=6.0, fontweight="bold", color="#9A5B0B", va="top")
    ax_i2 = add_inset(fig, 0.029, 0.244, 0.174, 0.144, z=3, ec=S.AMBER)
    ax_i2.imshow(im_calm)
    ax_i2.add_patch(Polygon(i2["quad_prev"], closed=True, fill=False, ec="white", lw=0.85, ls="--", zorder=4))
    ax_i2.add_patch(Polygon(i2["quad_curr"], closed=True, fill=False, ec="#F59E0B", lw=1.2, zorder=5))
    ax_i2.text(0.04, 0.93, "0.72x active viewport", transform=ax_i2.transAxes, fontsize=4.8,
               color="white", fontweight="bold", va="top",
               bbox=dict(boxstyle="round,pad=0.14", fc="black", alpha=0.60, ec="none"), zorder=6)
    ax_i2.text(0.96, 0.07, f"L4: {float(i2['ang_curr']):.1f} deg roll", transform=ax_i2.transAxes,
               fontsize=4.8, color="#FDE047", fontweight="bold", ha="right", va="bottom",
               bbox=dict(boxstyle="round,pad=0.14", fc="black", alpha=0.60, ec="none"), zorder=6)
    ax.text(0.116, 0.212, "Known warp → exact Oracle ceiling", fontsize=4.9,
            color=S.INK2, ha="center", va="bottom")

    # --- Card I3: Controlled Angular Jitter Fan Rendering ---
    add_card(ax, 0.021, 0.026, 0.190, 0.164, fc=S.AMBER_BG, ec=S.AMBER, lw=0.85, ls="--", r=0.010, z=2)
    ax.text(0.029, 0.182, "I3: Controlled Angular Jitter", fontsize=6.0, fontweight="bold", color="#9A5B0B", va="top")
    ax_i3 = add_inset(fig, 0.029, 0.062, 0.174, 0.102, z=3, ec=S.AMBER)
    ax_i3.set_facecolor("white")
    ax_i3.set_xlim(0, 10)
    ax_i3.set_ylim(0, 5.6)
    # Render angular jitter fan from optical center
    ox, oy = 1.6, 2.8
    ax_i3.add_patch(Wedge((ox, oy), 6.8, -24, 24, fc=S.VERM, alpha=0.16, ec=S.VERM, lw=0.7, ls="--"))    # large roll jitter
    ax_i3.add_patch(Wedge((ox, oy), 6.8, -6.5, 6.5, fc=S.TEAL, alpha=0.28, ec=S.TEAL, lw=0.85))           # sub-degree tolerance
    ax_i3.scatter([ox], [oy], s=20, color=S.NAVY, zorder=5)
    ax_i3.text(9.6, 3.00, "Sub-degree: safe", fontsize=4.65, color="#0A664F", fontweight="bold", va="center", ha="right")
    ax_i3.text(9.6, 4.78, "1–4° jitter: edge swing", fontsize=4.55, color=S.VERM, fontweight="bold", va="center", ha="right")
    ax_i3.text(9.6, 0.78, "0.05–4.0° roll perturbation", fontsize=4.5, color=S.INK2, va="center", ha="right")
    ax.text(0.116, 0.032, "Tests rotational sensitivity & peripheral drift", fontsize=4.95,
            color=S.INK2, ha="center", va="bottom")

    # ======================================================================
    # LANE 1 (TOP): [C1] POSE-FREE EGO-MOTION MEASUREMENT & PROFILING
    # ======================================================================
    add_card(ax, 0.244, 0.664, 0.724, 0.264, fc="#F8FAFC", ec=S.TEAL, lw=0.85, r=0.012, z=1)
    add_badge(ax, 0.254, 0.896, 0.038, 0.022, "C1", bg=S.TEAL)
    ax.text(0.298, 0.907, "Pose-Free Ego-Motion Measurement & Cross-Benchmark Profiling (Secs. 3.2, 4.2)",
            fontsize=6.75, fontweight="bold", color=S.NAVY, va="center")

    # Module 1A: Real 2D FFT Phase Correlation Heatmap
    add_card(ax, 0.254, 0.678, 0.216, 0.208, fc="white", ec="#475569", lw=0.75, r=0.009, z=2)
    ax.text(0.362, 0.878, "2D FFT Cross-Power Peak", fontsize=6.0, fontweight="bold", color=S.INK,
            ha="center", va="top")
    ax_pc = add_inset(fig, 0.263, 0.714, 0.198, 0.136, z=3)
    corr = f2["corr"]
    cy, cx = corr.shape[0] // 2, corr.shape[1] // 2
    r_h, r_w = 24, 38
    sub_c = np.maximum(corr[cy - r_h:cy + r_h, cx - r_w:cx + r_w], 0)
    sub_c = np.power(sub_c / (sub_c.max() + 1e-9), 0.45)
    ax_pc.imshow(sub_c, cmap="magma", aspect="auto", interpolation="bilinear")
    pk_y, pk_x = np.unravel_index(np.argmax(sub_c), sub_c.shape)
    ax_pc.axhline(r_h, color="white", lw=0.45, ls=":", alpha=0.65)
    ax_pc.axvline(r_w, color="white", lw=0.45, ls=":", alpha=0.65)
    ax_pc.scatter([pk_x], [pk_y], s=26, facecolors="none", edgecolors="#38BDF8", lw=1.15, zorder=5)
    ax_pc.annotate("", xy=(pk_x, pk_y), xytext=(r_w, r_h),
                   arrowprops=dict(arrowstyle="-|>", color="#38BDF8", lw=1.0, mutation_scale=6))
    ax_pc.text(0.04, 0.92, "Translation peak", transform=ax_pc.transAxes, fontsize=5.0,
               color="white", fontweight="bold", va="top")
    ax_pc.text(0.96, 0.08, "15.8 px | conf 0.97", transform=ax_pc.transAxes, fontsize=4.8,
               color="#FDE047", fontweight="bold", ha="right", va="bottom")
    ax.text(0.362, 0.684, "Global shift without IMU or camera pose", fontsize=5.1,
            color=S.INK2, ha="center", va="bottom")

    # Module 1B: Real Sequence Shift & Maneuver Burst Waveform
    add_card(ax, 0.492, 0.678, 0.228, 0.208, fc=S.TEAL_BG, ec=S.TEAL, lw=0.85, r=0.009, z=2)
    ax.text(0.606, 0.878, "Shift Speed & Maneuver Bursts", fontsize=6.0, fontweight="bold",
            color="#0A664F", ha="center", va="top")
    ax_dt = add_inset(fig, 0.502, 0.716, 0.208, 0.132, z=3)
    ax_dt.set_facecolor("white")
    dose = np.nan_to_num(f2["dose"])
    trans = np.nan_to_num(f2["trans"])
    sl = slice(75, 195)
    ts = np.arange(75, 195)
    q80 = np.percentile(dose[1:], 80)
    ymax_dt = max(dose[sl].max() * 1.18, 22)
    ax_dt.axhspan(q80, ymax_dt, color=S.VERM, alpha=0.10)
    ax_dt.axhline(q80, color=S.VERM, lw=0.55, ls=":", alpha=0.70)
    ax_dt.plot(ts, dose[sl], color=S.BLUE, lw=1.05, label="Shift speed")
    ax_dt.plot(ts, trans[sl], color=S.AMBER, lw=0.80, alpha=0.88, label="Turn burst")
    t_f2 = int(f2["t_f2"])
    ax_dt.scatter([t_f2], [dose[t_f2]], s=18, color=S.VERM, zorder=5)
    ax_dt.annotate("Frame 138", xy=(t_f2, dose[t_f2]), xytext=(t_f2 + 9, dose[t_f2] + 8),
                   fontsize=4.7, color=S.VERM, fontweight="bold",
                   arrowprops=dict(arrowstyle="-", color=S.VERM, lw=0.6))
    ax_dt.text(108, ymax_dt * 0.90, "Top 20% severe zone", fontsize=4.6, color=S.VERM,
               ha="center", va="top", fontweight="bold",
               bbox=dict(boxstyle="round,pad=0.12", fc="white", alpha=0.85, ec="none"))
    ax_dt.set_xlim(75, 194)
    ax_dt.set_ylim(0, ymax_dt)
    ax_dt.legend(loc="lower right", fontsize=4.5, handlelength=0.95, borderaxespad=0.15, frameon=True,
                 facecolor="white", edgecolor="none")
    ax.text(0.606, 0.684, "Captures sustained panning & abrupt turns", fontsize=5.1,
            color=S.INK2, ha="center", va="bottom")

    # Module 1C: Target-Scale Normalized Overlap Rendering
    add_card(ax, 0.742, 0.678, 0.216, 0.208, fc=S.TEAL_BG, ec=S.TEAL, lw=0.85, r=0.009, z=2)
    ax.text(0.850, 0.878, "Scale-Normalized Motion Regime", fontsize=5.95, fontweight="bold",
            color="#0A664F", ha="center", va="top")
    ax_rd = add_inset(fig, 0.751, 0.716, 0.198, 0.132, z=3)
    ax_rd.set_facecolor("white")
    ax_rd.set_xlim(0, 10)
    ax_rd.set_ylim(0, 5.4)
    # Low relative shift (UAVDT-like: shift << box size)
    ax_rd.add_patch(patches.Rectangle((0.45, 2.95), 2.5, 1.75, fill=False, ec=S.MUTED, lw=0.9, ls="--"))
    ax_rd.add_patch(patches.Rectangle((0.95, 2.95), 2.5, 1.75, fc=S.BLUE, alpha=0.22, ec=S.BLUE, lw=0.95))
    ax_rd.text(3.75, 3.82, "Small shift vs. box\nOverlap preserved", fontsize=4.75,
               color=S.BLUE, va="center", fontweight="bold", linespacing=1.1)
    # High relative shift (VisDrone-like: shift > box size)
    ax_rd.add_patch(patches.Rectangle((0.45, 0.55), 1.35, 1.25, fill=False, ec=S.MUTED, lw=0.9, ls="--"))
    ax_rd.add_patch(patches.Rectangle((2.35, 0.55), 1.35, 1.25, fc=S.VERM, alpha=0.24, ec=S.VERM, lw=0.95))
    ax_rd.annotate("", xy=(2.35, 1.18), xytext=(1.20, 1.18),
                   arrowprops=dict(arrowstyle="-|>", color=S.VERM, lw=0.95, mutation_scale=6))
    ax_rd.text(3.95, 1.18, "Shift exceeds box\nOverlap lost (9x gap)", fontsize=4.75,
               color=S.VERM, va="center", fontweight="bold", linespacing=1.1)
    ax.text(0.850, 0.684, "Explains VisDrone vs. UAVDT sensitivity", fontsize=5.1,
            color=S.INK2, ha="center", va="bottom")

    add_arrow(ax, 0.470, 0.782, 0.492, 0.782, color=S.NAVY, lw=0.95)
    add_arrow(ax, 0.720, 0.782, 0.742, 0.782, color=S.NAVY, lw=0.95)

    # ======================================================================
    # LANE 2 (MIDDLE): [C2] STATE-COUPLED GEOMETRY & UC-CMC
    # ======================================================================
    add_card(ax, 0.244, 0.302, 0.724, 0.344, fc="#F0FAF7", ec=S.TEAL, lw=1.0, r=0.012, z=1)
    add_badge(ax, 0.254, 0.616, 0.038, 0.022, "C2", bg=S.TEAL)
    ax.text(0.298, 0.627, "State-Coupled Geometry & Uncertainty-Calibrated CMC (Secs. 3.3–3.5, <0.45 ms/frame)",
            fontsize=6.70, fontweight="bold", color="#0A664F", va="center")

    # Module 2A: Real SOF Inliers + Radial Uncertainty Field
    add_card(ax, 0.254, 0.316, 0.274, 0.288, fc="white", ec=S.BLUE, lw=0.85, r=0.009, z=2)
    ax.text(0.391, 0.596, "Sparse Flow & Spatial Uncertainty Field",
            fontsize=5.95, fontweight="bold", color=S.NAVY, ha="center", va="top")
    ax_sof = add_inset(fig, 0.262, 0.352, 0.258, 0.220, z=3)
    ax_sof.imshow(im_curr)
    pbar = f2["pbar"]
    n_in = float(f2["n_in"])
    d2 = float(f2["d2"])
    s2 = float(f2["s2"])
    gx_m, gy_m = np.meshgrid(np.linspace(0, W_im, 120), np.linspace(0, H_im, 72))
    std_map = np.sqrt((s2 / n_in) * (1.0 + ((gx_m - pbar[0]) ** 2 + (gy_m - pbar[1]) ** 2) / d2))
    ax_sof.imshow(std_map, extent=[0, W_im, H_im, 0], cmap="turbo", alpha=0.28, zorder=3)
    cs = ax_sof.contour(gx_m, gy_m, std_map, levels=[0.50, 0.65, 0.80, 0.95],
                        colors="#FDE047", linewidths=0.75, alpha=0.92, zorder=4)
    ax_sof.clabel(cs, fmt="%.2f px", fontsize=4.5, inline=True, colors="#FEF08A")
    pf, qf, inl = f2["p_full"], f2["q_full"], f2["inl"]
    p_in, q_in = pf[inl], qf[inl]
    ax_sof.scatter(p_in[:, 0], p_in[:, 1], s=6.5, c="#38BDF8", edgecolors="white", lw=0.35, zorder=5)
    for (x1, y1), (x2, y2) in zip(p_in, q_in):
        ax_sof.plot([x1, x1 + (x2 - x1) * 2.5], [y1, y1 + (y2 - y1) * 2.5],
                    color="#38BDF8", lw=0.65, alpha=0.9, zorder=5)
    ax_sof.scatter([pbar[0]], [pbar[1]], s=34, marker="*", c="#FDE047", edgecolors="black", lw=0.5, zorder=6)
    ax_sof.text(pbar[0] + 24, pbar[1] - 18, "Inlier centroid", fontsize=4.8, color="#FEF08A",
                fontweight="bold", path_effects=stroke, zorder=7)
    ax_sof.text(0.03, 0.06, "24/25 flow inliers + radial contours", transform=ax_sof.transAxes, fontsize=4.55,
                color="#E0F2FE", fontweight="bold", va="bottom",
                bbox=dict(boxstyle="round,pad=0.14", fc="black", alpha=0.58, ec="none"), zorder=7)
    ax_sof.set_xlim(0, W_im)
    ax_sof.set_ylim(H_im, 0)
    ax.text(0.391, 0.323, "Warp uncertainty grows toward frame edges", fontsize=5.05,
            color=S.INK2, ha="center", va="bottom")

    # Module 2B: Shape-Preserving Box Update & Flow Failure Fallback
    add_card(ax, 0.548, 0.316, 0.194, 0.288, fc="white", ec=S.TEAL, lw=0.90, r=0.009, z=2)
    ax.text(0.645, 0.596, "Shape-Preserving Update\n& Automatic Fallback", fontsize=5.9, fontweight="bold",
            color="#0A664F", ha="center", va="top", linespacing=1.12)
    ax_f = add_inset(fig, 0.556, 0.396, 0.178, 0.162, z=3)
    ax_f.set_facecolor("#F8FAFC")
    ax_f.set_xlim(0, 10)
    ax_f.set_ylim(0, 8.2)
    # Naive corner AABB problem rendering
    ax_f.add_patch(patches.Rectangle((0.75, 4.55), 2.85, 2.55, fill=False, ec=S.VERM, lw=0.95, ls="--"))
    rot_poly = Polygon([(1.30, 4.80), (3.30, 5.30), (2.85, 6.75), (0.85, 6.25)], closed=True,
                       fc=S.VERM, alpha=0.20, ec=S.VERM, lw=0.8)
    ax_f.add_patch(rot_poly)
    ax_f.text(3.95, 5.82, "Naive corner warp\nBox bloating (-22.9 pts)", fontsize=4.75, color=S.VERM,
              va="center", fontweight="bold", linespacing=1.12)
    # Shape-preserving similarity solution rendering
    ax_f.add_patch(patches.Rectangle((1.05, 1.05), 2.25, 1.75, fc=S.TEAL, alpha=0.24, ec=S.TEAL, lw=1.1))
    ax_f.scatter([2.175], [1.925], s=14, color=S.TEAL, zorder=5)
    ax_f.text(3.95, 1.92, "Similarity center warp\nExact scale & aspect", fontsize=4.75, color="#0A664F",
              va="center", fontweight="bold", linespacing=1.12)
    add_card(ax, 0.555, 0.326, 0.180, 0.058, fc=S.AMBER_BG, ec=S.AMBER, lw=0.65, r=0.006, z=3)
    ax.text(0.645, 0.355, "If optical flow fit is rejected:\nphase-shift fallback + calibrated var.",
            fontsize=4.55, color=S.NAVY, ha="center", va="center", linespacing=1.18)

    # Module 2C: Spatial Covariance Propagation & Lever-Arm Gating
    add_card(ax, 0.762, 0.316, 0.196, 0.288, fc="white", ec=S.TEAL, lw=0.90, r=0.009, z=2)
    ax.text(0.860, 0.596, "Spatial Covariance &\nLever-Arm Adaptive Gate", fontsize=5.9, fontweight="bold",
            color="#0A664F", ha="center", va="top", linespacing=1.12)
    ax_cb = add_inset(fig, 0.770, 0.396, 0.180, 0.162, z=3)
    ax_cb.set_facecolor("#F8FAFC")
    ax_cb.set_xlim(0, 10)
    ax_cb.set_ylim(0, 8.2)
    # Inlier centroid + lever-arm ray
    ax_cb.scatter([1.7], [4.2], s=28, marker="*", color=S.AMBER, edgecolors=S.NAVY, lw=0.5, zorder=5)
    ax_cb.text(1.7, 2.85, "Centroid", fontsize=4.7, color=S.NAVY, ha="center", fontweight="bold")
    ax_cb.plot([1.7, 7.5], [4.2, 3.1], color=S.MUTED, lw=0.8, ls=":")
    ax_cb.text(4.8, 4.05, "Lever arm", fontsize=4.6, color=S.INK2, ha="center")
    # Near target: tight gate
    ax_cb.add_patch(patches.Rectangle((2.55, 5.05), 1.35, 1.05, fc=S.BLUE, alpha=0.22, ec=S.BLUE, lw=0.85))
    ax_cb.add_patch(patches.Rectangle((2.35, 4.85), 1.75, 1.45, fill=False, ec=S.TEAL, lw=0.9, ls="--"))
    ax_cb.text(3.22, 6.82, "Center: tight gate", fontsize=4.65, color="#0A664F", ha="center", fontweight="bold")
    # Peripheral target: roll drift rescued by expanded gate
    ax_cb.add_patch(patches.Rectangle((6.20, 1.75), 2.65, 2.45, fc=S.TEAL, alpha=0.14, ec=S.TEAL, lw=1.0, ls="--"))
    ax_cb.add_patch(patches.Rectangle((6.55, 2.55), 1.30, 1.00, fill=False, ec=S.BLUE, lw=0.85))
    ax_cb.add_patch(patches.Rectangle((7.15, 2.15), 1.30, 1.00, fc=S.TEAL, alpha=0.28, ec=S.TEAL, lw=0.95))
    ax_cb.annotate("", xy=(7.80, 2.65), xytext=(7.20, 3.05),
                   arrowprops=dict(arrowstyle="-|>", color=S.VERM, lw=0.85, mutation_scale=5.5))
    ax_cb.text(7.52, 0.88, "Edge: expanded gate", fontsize=4.65, color="#0A664F", ha="center", fontweight="bold")
    add_card(ax, 0.770, 0.326, 0.180, 0.058, fc=S.TEAL_BG, ec=S.TEAL, lw=0.65, r=0.006, z=3)
    ax.text(0.860, 0.355, "Injects position-dependent warp variance\ninto Kalman state & IoU search margin",
            fontsize=4.8, color=S.NAVY, ha="center", va="center", linespacing=1.18)

    add_arrow(ax, 0.528, 0.460, 0.548, 0.460, color=S.TEAL, lw=1.05)
    add_arrow(ax, 0.742, 0.460, 0.762, 0.460, color=S.TEAL, lw=1.05)

    # ======================================================================
    # LANE 3 (BOTTOM): [C3 & C4] 3D POSE SUITE & ZERO-LEAKAGE CAUSAL AUDIT
    # ======================================================================
    add_card(ax, 0.244, 0.016, 0.724, 0.256, fc="#F8FAFC", ec="#94A3B8", lw=0.80, r=0.012, z=1)
    add_badge(ax, 0.254, 0.243, 0.062, 0.021, "C3 & C4", bg=S.NAVY)
    ax.text(0.322, 0.253, "3D Pose Verification & Zero-Leakage Paired Audit (Secs. 4–5)",
            fontsize=6.65, fontweight="bold", color=S.NAVY, va="center")

    # Module 3A: [C4] 80-Clip 3D Pose Suite + Frozen Detection Cache
    add_card(ax, 0.254, 0.028, 0.228, 0.206, fc="white", ec="#475569", lw=0.75, r=0.009, z=2)
    ax.text(0.368, 0.226, "C4: 3D Pose Suite & Shared Cache", fontsize=5.85, fontweight="bold", color=S.NAVY,
            ha="center", va="top")
    # Left sub-inset: 3D 6-DOF flight path & camera frustums (80 clips, 5,038 views)
    ax_3d = add_inset(fig, 0.262, 0.066, 0.102, 0.132, z=3)
    ax_3d.set_facecolor("#0F172A")
    ax_3d.set_xlim(0, 10)
    ax_3d.set_ylim(0, 10)
    # Perspective ground grid
    for gx_l in np.linspace(1.0, 9.0, 5):
        ax_3d.plot([5.0 + (gx_l - 5.0) * 0.45, gx_l], [3.6, 0.6], color="#334155", lw=0.45)
    for gy_l in (1.1, 2.0, 2.8, 3.6):
        ax_3d.plot([1.2, 8.8], [gy_l, gy_l], color="#334155", lw=0.45)
    # 3D trajectory curve & camera frustums
    t_p = np.linspace(1.4, 8.6, 40)
    y_p = 7.2 + 1.1 * np.sin((t_p - 1.4) * 0.75)
    ax_3d.plot(t_p, y_p, color="#38BDF8", lw=1.1, zorder=4)
    for fx, fy in ((2.2, 7.8), (5.0, 7.7), (7.8, 6.4)):
        ax_3d.add_patch(Polygon([(fx, fy), (fx - 0.85, fy - 2.2), (fx + 0.85, fy - 2.2)],
                                closed=True, fc="#2DD4BF", alpha=0.22, ec="#2DD4BF", lw=0.65, zorder=5))
        ax_3d.scatter([fx], [fy], s=9, color="#FDE047", zorder=6)
    ax_3d.text(5.0, 9.3, "80 clips | 5,038 views", fontsize=4.35, color="white",
               fontweight="bold", ha="center", va="top")
    ax_3d.text(5.0, 0.7, "6-DOF GT poses", fontsize=4.3, color="#93C5FD", ha="center", va="bottom")

    # Right sub-inset: Frozen YOLO11l + OSNet detection crop
    ax_det = add_inset(fig, 0.370, 0.066, 0.104, 0.132, z=3)
    dets = f2["det_curr"]
    dcx = np.median((dets[:, 0] + dets[:, 2]) / 2) if len(dets) > 5 else W_im * 0.45
    dcy = np.median((dets[:, 1] + dets[:, 3]) / 2) if len(dets) > 5 else H_im * 0.55
    cw, ch = 460, 320
    cx1 = int(np.clip(dcx - cw / 2, 0, W_im - cw))
    cy1 = int(np.clip(dcy - ch / 2, 0, H_im - ch))
    ax_det.imshow(im_curr[cy1:cy1 + ch, cx1:cx1 + cw])
    for b in dets:
        if b[2] > cx1 and b[0] < cx1 + cw and b[3] > cy1 and b[1] < cy1 + ch:
            bx1, by1 = max(b[0], cx1) - cx1, max(b[1], cy1) - cy1
            bx2, by2 = min(b[2], cx1 + cw) - cx1, min(b[3], cy1 + ch) - cy1
            ax_det.add_patch(patches.Rectangle((bx1, by1), bx2 - bx1, by2 - by1,
                                               fill=False, ec="#22C55E", lw=0.75))
    ax_det.text(0.50, 0.93, "YOLO11l + OSNet", transform=ax_det.transAxes, fontsize=4.25,
                color="white", fontweight="bold", va="top", ha="center",
                bbox=dict(boxstyle="round,pad=0.12", fc="black", alpha=0.60, ec="none"))
    ax.text(0.368, 0.034, "Verifies pose-free proxy & freezes detections", fontsize=4.95,
            color=S.INK2, ha="center", va="bottom")

    # Module 3B: [C3] 10-Tracker Paired Matrix & Alternative Controls
    add_card(ax, 0.502, 0.028, 0.224, 0.206, fc="white", ec="#475569", lw=0.75, r=0.009, z=2)
    ax.text(0.614, 0.226, "C3: 10 Trackers & Causal Controls", fontsize=5.85, fontweight="bold", color=S.INK,
            ha="center", va="top")
    pills = [
        ("ByteTrack", S.BLUE), ("OC-SORT", S.VERM), ("BoT-SORT", S.TEAL),
        ("DeepOC", S.AMBER), ("Hybrid", S.PINK), ("BoostTrk", S.FOREST),
        ("Strong", S.PURPLE), ("OccluBst", S.CRIMSON), ("TrackTrack", S.DEEPB),
    ]
    for idx, (pname, pcol) in enumerate(pills):
        r_i, c_i = divmod(idx, 3)
        px_i = 0.510 + c_i * 0.071
        py_i = 0.168 - r_i * 0.036
        add_card(ax, px_i, py_i, 0.066, 0.028, fc="#F8FAFC", ec=pcol, lw=0.75, r=0.005, z=3)
        ax.text(px_i + 0.033, py_i + 0.014, pname, fontsize=4.85, color=pcol,
                fontweight="bold", ha="center", va="center", zorder=4)
    add_card(ax, 0.508, 0.058, 0.212, 0.026, fc="#F1F5F9", ec="#94A3B8", lw=0.55, r=0.004, z=3)
    ax.text(0.614, 0.071, "Controls: Q-scaling | val tuning | SFSORT",
            fontsize=4.5, color=S.NAVY, ha="center", va="center", fontweight="bold", zorder=4)
    ax.text(0.614, 0.034, "Identical inputs across all paired arms", fontsize=4.95,
            color=S.INK2, ha="center", va="bottom")

    # Module 3C: [C3] TrackEval HOTA & Rigorous Statistical Verification
    add_card(ax, 0.746, 0.028, 0.212, 0.206, fc=S.TEAL_BG, ec=S.TEAL, lw=0.85, r=0.009, z=2)
    ax.text(0.852, 0.226, "C3: Statistical & SOTA Audit", fontsize=5.9, fontweight="bold",
            color="#0A664F", ha="center", va="top")
    # Visual mini dumbbell inset showing No CMC -> UC-CMC -> Oracle proximity
    ax_bar = add_inset(fig, 0.756, 0.160, 0.192, 0.044, z=3, ec=S.BORDER)
    ax_bar.set_facecolor("white")
    ax_bar.set_xlim(40.4, 57.0)
    ax_bar.set_ylim(-0.5, 0.5)
    ax_bar.plot([44.3, 51.4], [0, 0], color=S.TEAL, lw=2.2, zorder=2)
    ax_bar.scatter([44.3], [0], s=22, facecolors="white", edgecolors=S.VERM, lw=1.2, zorder=4)
    ax_bar.scatter([51.4], [0], s=28, color=S.TEAL, edgecolors="white", lw=0.5, zorder=5)
    ax_bar.text(43.8, 0.02, "44.3", fontsize=4.6, color=S.VERM, fontweight="bold", ha="right", va="center")
    ax_bar.text(51.9, 0.02, "51.4 HOTA", fontsize=4.65, color="#0A664F", fontweight="bold", ha="left", va="center")
    audit_lines = [
        ("Official TrackEval HOTA, IDF1, MOTA", S.NAVY, True),
        ("Paired Wilcoxon + Holm & 95% CI", S.INK, False),
        ("TOST equivalence on low-dose UAVDT", S.INK, False),
        ("Within 0.13 HOTA of exact Oracle", "#0A664F", True),
    ]
    for idx, (txt, col, bold) in enumerate(audit_lines):
        yy = 0.136 - idx * 0.026
        ax.text(0.755, yy, "• " + txt, fontsize=5.0, color=col,
                fontweight="bold" if bold else "normal", va="center", ha="left")

    add_arrow(ax, 0.482, 0.131, 0.502, 0.131, color=S.NAVY, lw=0.95)
    add_arrow(ax, 0.726, 0.131, 0.746, 0.131, color=S.NAVY, lw=0.95)

    # ======================================================================
    # CLEAN ORTHOGONAL CROSS-LANE ROUTING (ZERO COLLISIONS)
    # ======================================================================
    # Left problem/video spine -> Lanes 1, 2, 3
    ax.plot([0.211, 0.231], [0.730, 0.730], color=S.NAVY, lw=1.0, zorder=5)
    ax.plot([0.231, 0.231], [0.131, 0.782], color=S.NAVY, lw=1.0, zorder=5)
    add_arrow(ax, 0.231, 0.782, 0.254, 0.782, color=S.NAVY, lw=1.0, ms=6.8)
    add_arrow(ax, 0.231, 0.460, 0.254, 0.460, color=S.NAVY, lw=1.0, ms=6.8)
    add_arrow(ax, 0.231, 0.131, 0.254, 0.131, color=S.NAVY, lw=1.0, ms=6.8)

    # Interventions I1/I2 feed into spine
    add_arrow(ax, 0.211, 0.504, 0.231, 0.504, color=S.AMBER, lw=0.9, ls="--", ms=6.0)
    add_arrow(ax, 0.211, 0.311, 0.231, 0.311, color=S.AMBER, lw=0.9, ls="--", ms=6.0)

    # Intervention I3 (Angular Jitter) -> Warp Perturbation between Module 2A and 2B
    ax.plot([0.211, 0.237, 0.237, 0.538], [0.108, 0.108, 0.285, 0.285],
            color=S.AMBER, lw=0.9, ls="--", zorder=5)
    add_arrow(ax, 0.538, 0.285, 0.538, 0.450, color=S.AMBER, lw=0.9, ls="--", ms=6.2)
    ax.text(0.415, 0.287, "I3: inject angular roll jitter", fontsize=5.0, color="#9A5B0B",
            fontweight="bold", ha="center", va="bottom",
            bbox=dict(fc="white", ec="none", pad=0.4), zorder=7)

    # Lane 2 (UC-CMC) -> Lane 3 (10 Trackers) routed cleanly to the right of Lane 3 header
    ax.plot([0.860, 0.860, 0.714], [0.316, 0.285, 0.285], color=S.TEAL, lw=1.1, zorder=6)
    add_arrow(ax, 0.714, 0.285, 0.714, 0.234, color=S.TEAL, lw=1.1, ms=7.2)
    ax.text(0.792, 0.287, "aligned state + calibrated gate", fontsize=4.95,
            color="#0A664F", fontweight="bold", ha="center", va="bottom",
            bbox=dict(fc="white", ec="none", pad=0.4), zorder=7)

    # Lane 1 (Scale-Normalized Motion) -> Lane 3 (Audit) in dedicated right gutter
    ax.plot([0.958, 0.979, 0.979], [0.782, 0.782, 0.131], color=S.BLUE, lw=0.9, ls=":", zorder=5)
    add_arrow(ax, 0.979, 0.131, 0.958, 0.131, color=S.BLUE, lw=0.9, ls=":", ms=6.2)
    ax.text(0.988, 0.460, "stratified motion audit", fontsize=5.1, color=S.BLUE,
            fontweight="bold", rotation=90, va="center", ha="center", zorder=7)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=600, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("WROTE", OUT)


if __name__ == "__main__":
    main()
