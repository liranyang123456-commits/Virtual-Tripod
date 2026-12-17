#!/usr/bin/env python3
"""Render unified, publication-grade Figure 1 for IJCV double-column layout (160 mm).

Combines:
  (a) 3D UAV camera-frustum ego-motion rendering + real VisDrone f138 uncompensated failure
      (15.8 px shift -> 17 ID switches in one frame)
  (b) Virtual Tripod compensated view (0 ID switches) + 3D spatial lever-arm uncertainty geometry
  (c) Universal mechanism: ID switches vs. target-scale-normalized relative dose (VisDrone & UAVDT)
  (d) Cross-benchmark 9x exposure disparity explaining divergent CMC gains (+2.2 to +4.7 HOTA; 51.4 calibrated)

Design constraints:
  - Restrained academic palette (soft ice-blue tint + steel-blue + muted vermilion for failure only)
  - Uniform-curvature curved connectors, classic 3D isometric modules, centered compact text
  - Strictly zero AI-style labels (no Stage I/II/III, Step 1/2/3, C1-C4, or I1-I3)

Output: paper/figs/fig_teaser_unified.png (600 DPI)
"""
from __future__ import annotations

import json
import math
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.patheffects as pe
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Ellipse
import numpy as np

import ijcv_style as S

DATA = S.DATA
VIS = S.VIS
OUT = S.OUT / "fig_teaser_unified.png"

# Restrained IJCV palette
TINT_BG    = "#F5F8FC"
TINT_CARD  = "#EBF3FA"
TINT_3D_T  = "#E3EFFA"
TINT_3D_F  = "#C6DDF1"
TINT_3D_S  = "#96BBE0"
ACCENT     = "#24527A"
BLUE       = "#1D63B8"
TEAL       = "#0F8B6D"
VERM       = "#D94E2A"
INK        = "#1E293B"
INK2       = "#475569"
BORDER     = "#C4D4E4"
CURVE_RAD  = 0.14


def add_card(ax, x, y, w, h, fc="white", ec=BORDER, lw=0.75, r=0.010, z=1):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z,
    )
    ax.add_patch(p)
    return p


def add_curved_arrow(ax, x1, y1, x2, y2, rad=CURVE_RAD, lw=1.05, color=ACCENT, ls="-", z=10, ms=6.2):
    a = FancyArrowPatch(
        (x1, y1), (x2, y2),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle=f"-|>,head_length={ms*0.65},head_width={ms*0.35}",
        color=color, linewidth=lw, linestyle=ls, zorder=z,
        shrinkA=0.8, shrinkB=0.8,
    )
    ax.add_patch(a)
    return a


def draw_uav_frustum_scene(ax):
    """Clean 3D isometric schematic of UAV yaw/roll shifting the ground-plane frustum."""
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.6)
    ax.set_facecolor(TINT_BG)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(BORDER)
        sp.set_linewidth(0.65)

    # Perspective road/ground plane
    ground = Polygon([(0.4, 0.5), (9.6, 0.5), (8.4, 3.2), (1.6, 3.2)],
                     closed=True, fc="#E8EEF5", ec=BORDER, lw=0.6, zorder=1)
    ax.add_patch(ground)
    # Subtle perspective grid lines
    for frac in (0.25, 0.50, 0.75):
        x_bot = 0.4 + frac * 9.2
        x_top = 1.6 + frac * 6.8
        ax.plot([x_bot, x_top], [0.5, 3.2], color="#CBD5E1", lw=0.45, zorder=2)
    for y_g, xl, xr in ((1.2, 0.72, 9.28), (2.1, 1.12, 8.88)):
        ax.plot([xl, xr], [y_g, y_g], color="#CBD5E1", lw=0.45, zorder=2)

    # Static ground vehicles (isometric blocks)
    for vx, vy in ((2.6, 1.45), (4.6, 1.65), (6.5, 1.50)):
        ax.add_patch(patches.Rectangle((vx, vy), 0.75, 0.36, fc="#64748B", ec=INK, lw=0.5, zorder=4))
        ax.add_patch(patches.Rectangle((vx + 0.12, vy + 0.36), 0.50, 0.16, fc="#94A3B8", ec=INK, lw=0.45, zorder=4))

    # Frustum t-1 (dashed steel-blue) and t (shifted solid coral-tinted)
    cam1 = (3.7, 6.25)
    cam2 = (5.4, 6.38)
    f1_pts = [(1.7, 1.05), (5.9, 1.05), (5.5, 2.55), (2.2, 2.55)]
    f2_pts = [(3.4, 0.92), (7.8, 1.12), (7.3, 2.68), (3.9, 2.48)]

    ax.add_patch(Polygon(f1_pts, closed=True, fc=TINT_3D_F, ec=ACCENT, lw=0.85, ls="--", alpha=0.45, zorder=3))
    ax.add_patch(Polygon(f2_pts, closed=True, fc="#FDE2DA", ec=VERM, lw=0.95, alpha=0.42, zorder=5))

    # Frustum rays
    for pt in (f1_pts[0], f1_pts[1], f1_pts[3]):
        ax.plot([cam1[0], pt[0]], [cam1[1], pt[1]], color=ACCENT, lw=0.55, ls=":", alpha=0.7, zorder=3)
    for pt in (f2_pts[0], f2_pts[1], f2_pts[2]):
        ax.plot([cam2[0], pt[0]], [cam2[1], pt[1]], color=VERM, lw=0.60, ls="-", alpha=0.65, zorder=5)

    # Minimalist UAV silhouettes at t-1 and t
    for (cx, cy), col, lbl, alpha in ((cam1, ACCENT, "t-1", 0.80), (cam2, VERM, "t", 1.0)):
        ax.plot([cx - 0.52, cx + 0.52], [cy, cy], color=col, lw=1.6, alpha=alpha, zorder=7)
        ax.add_patch(patches.Rectangle((cx - 0.21, cy - 0.13), 0.42, 0.26, fc=col, ec="white", lw=0.5, alpha=alpha, zorder=8))
        for rx in (cx - 0.52, cx + 0.52):
            ax.add_patch(Ellipse((rx, cy + 0.13), 0.42, 0.11, fc="white", ec=col, lw=0.65, alpha=alpha, zorder=8))
    ax.text(cam1[0] - 0.85, cam1[1], "t-1", fontsize=5.1, fontweight="bold", color=ACCENT, ha="right", va="center", zorder=9)
    ax.text(cam2[0] + 0.85, cam2[1], "t", fontsize=5.1, fontweight="bold", color=VERM, ha="left", va="center", zorder=9)

    # Curved motion arc between camera poses
    add_curved_arrow(ax, cam1[0] + 0.35, cam1[1] + 0.18, cam2[0] - 0.35, cam2[1] + 0.18,
                     rad=-0.26, lw=1.0, color=VERM, z=9, ms=5.5)
    ax.text(4.65, 7.22, "Yaw / bank / pan", fontsize=5.1, fontweight="bold", color=VERM, ha="center", va="center")

    # Global shift arrow on ground
    add_curved_arrow(ax, 3.1, 0.85, 5.1, 0.85, rad=0.14, lw=1.0, color=VERM, z=9, ms=5.2)
    ax.text(5.0, 0.22, "Global image shift mimics target motion", fontsize=4.8, color=INK2, ha="center", va="center")


def draw_lever_arm_inset(ax):
    """Clean 3D/2D geometric schematic of exact-similarity warp + radial lever-arm covariance."""
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.6)
    ax.set_facecolor(TINT_BG)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(BORDER)
        sp.set_linewidth(0.65)

    # Soft concentric uncertainty contours centered on static inlier centroid
    cx, cy = 2.75, 3.90
    for r, alp in ((4.5, 0.16), (3.1, 0.24), (1.8, 0.36)):
        ax.add_patch(Ellipse((cx, cy), r * 1.40, r * 1.02, fc=TINT_3D_F, ec=BORDER,
                             lw=0.55, ls="--", alpha=alp, zorder=1))

    # Static background inliers distributed across frame
    rng = np.random.default_rng(7)
    ix = rng.uniform(0.7, 9.1, 22)
    iy = rng.uniform(1.0, 6.4, 22)
    ax.scatter(ix, iy, s=8, color=ACCENT, alpha=0.45, lw=0, zorder=2)
    ax.scatter([cx], [cy], s=38, marker="*", color=ACCENT, edgecolor="white", lw=0.4, zorder=6)
    ax.text(cx - 0.15, cy - 0.55, "Inlier\ncentroid", fontsize=4.55, fontweight="bold", color=ACCENT,
            ha="center", va="top", linespacing=1.08, zorder=7)

    # Near-center target (tight uncertainty gate)
    ax.add_patch(patches.Rectangle((4.15, 4.55), 1.12, 0.84, fc=TINT_3D_S, ec=ACCENT, lw=0.85, zorder=5))
    ax.add_patch(patches.Rectangle((3.98, 4.38), 1.46, 1.18, fill=False, ec=TEAL, lw=0.85, ls="--", zorder=6))
    ax.text(4.71, 5.88, "Center: tight gate", fontsize=4.65, fontweight="bold", color=TEAL, ha="center", va="bottom")

    # Peripheral target (larger lever arm -> wider calibrated gate)
    tx, ty = 7.10, 2.55
    ax.plot([cx, tx], [cy, ty], color=ACCENT, lw=0.85, ls=":", zorder=4)
    ax.text(5.15, 3.45, "Lever arm", fontsize=4.5, color=ACCENT, ha="center", va="center", rotation=-18)
    ax.add_patch(patches.Rectangle((tx - 0.55, ty - 0.42), 1.10, 0.84, fc=TINT_3D_S, ec=ACCENT, lw=0.85, zorder=5))
    ax.add_patch(patches.Rectangle((tx - 0.98, ty - 0.80), 1.96, 1.60, fc=TINT_CARD, ec=TEAL, lw=1.0, ls="--", alpha=0.70, zorder=4))
    ax.text(6.85, 0.92, "Periphery: wider gate", fontsize=4.65, fontweight="bold", color=TEAL, ha="center", va="bottom")

    ax.text(5.0, 7.12, "Exact similarity + lever-arm variance", fontsize=5.0, fontweight="bold", color=ACCENT, ha="center", va="center")
    ax.text(5.0, 0.24, "Training-free, <0.45 ms/frame on CPU", fontsize=4.7, color=INK2, ha="center", va="center")


def draw_real_frame(ax, im, meta, arm, show, X1, X2, Y1, Y2, title, badge, bcol, foot_txt, foot_col):
    W3 = np.asarray(meta["W_sof"], float)

    def warp_box(b, H):
        c = np.array([[b[0], b[1], 1], [b[2], b[1], 1], [b[0], b[3], 1], [b[2], b[3], 1]], float) @ H.T
        c = c[:, :2] / c[:, 2:3]
        return np.r_[c.min(0), c.max(0)]

    ax.imshow(im[Y1:Y2, X1:X2])
    ax.set_xlim(0, X2 - X1)
    ax.set_ylim(Y2 - Y1, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(bcol)
        sp.set_linewidth(0.95)

    stroke = [pe.withStroke(linewidth=1.5, foreground="black")]
    for g in show:
        if arm == "off":
            p = np.asarray(meta["off_prev"][str(g)][1], float)
            pid0, pid1, b = meta["off_prev"][str(g)][0], meta["off_curr"][str(g)][0], np.asarray(meta["off_curr"][str(g)][1], float)
        else:
            p = warp_box(np.asarray(meta["sof_prev"][str(g)][1], float), W3)
            pid0, pid1, b = meta["sof_prev"][str(g)][0], meta["sof_curr"][str(g)][0], np.asarray(meta["sof_curr"][str(g)][1], float)
        ax.add_patch(patches.Rectangle(
            (p[0] - X1, p[1] - Y1), p[2] - p[0], p[3] - p[1],
            fill=False, lw=0.90, ls=(0, (2.2, 1.3)), ec="white", zorder=5,
        ))
        kept = (pid0 == pid1)
        col = "#38BDF8" if kept else "#FB7185"
        ax.add_patch(patches.Rectangle(
            (b[0] - X1, b[1] - Y1), b[2] - b[0], b[3] - b[1],
            fill=False, lw=1.30, ec=col, zorder=7,
        ))
        if arm == "off":
            pcx, pcy = (p[0] + p[2]) / 2 - X1, (p[1] + p[3]) / 2 - Y1
            bcx, bcy = (b[0] + b[2]) / 2 - X1, (b[1] + b[3]) / 2 - Y1
            ax.annotate("", xy=(bcx, bcy), xytext=(pcx, pcy),
                        arrowprops=dict(arrowstyle="-|>", color="#FDE047", lw=0.80, mutation_scale=5.0),
                        zorder=6)
        lbl = f"#{pid1 % 1000000}" if kept else f"{pid0 % 1000000}→{pid1 % 1000000}"
        ax.text(b[0] - X1, b[3] - Y1 + 2.2, lbl,
                color="white" if kept else "#FEF08A",
                fontsize=5.2, fontweight="bold", ha="left", va="top",
                path_effects=stroke, zorder=9)

    ax.set_title(title, fontsize=6.2, fontweight="bold", color=INK, pad=2.5)
    ax.text(0.03, 0.95, badge, transform=ax.transAxes, fontsize=5.2, fontweight="bold",
            color="white", ha="left", va="top", zorder=11,
            bbox=dict(boxstyle="round,pad=0.20", fc=bcol, ec="none", alpha=0.92))
    ax.text(0.97, 0.05, foot_txt, transform=ax.transAxes, fontsize=4.9, fontweight="bold",
            color=foot_col, ha="right", va="bottom", zorder=11,
            bbox=dict(boxstyle="round,pad=0.18", fc="#0F172A", ec="none", alpha=0.82))


def main():
    meta = json.loads((VIS / "fig1a_meta.json").read_text(encoding="utf-8"))
    im = cv2.cvtColor(cv2.imread(str(VIS / "f2_curr.jpg")), cv2.COLOR_BGR2RGB)
    rel = json.loads((DATA / "rel_dose.json").read_text(encoding="utf-8"))

    show = meta["show"][:4]
    W3 = np.asarray(meta["W_sof"], float)
    def warp_box(b, H):
        c = np.array([[b[0], b[1], 1], [b[2], b[1], 1], [b[0], b[3], 1], [b[2], b[3], 1]], float) @ H.T
        c = c[:, :2] / c[:, 2:3]
        return np.r_[c.min(0), c.max(0)]
    allb = np.array(
        [np.asarray(meta["off_prev"][str(g)][1], float) for g in show] +
        [warp_box(np.asarray(meta["sof_prev"][str(g)][1], float), W3) for g in show] +
        [np.asarray(meta["off_curr"][str(g)][1], float) for g in show] +
        [np.asarray(meta["sof_curr"][str(g)][1], float) for g in show]
    )
    x1, y1 = allb[:, :2].min(0)
    x2, y2 = allb[:, 2:].max(0)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    half = max(x2 - x1, (y2 - y1) * 1.44) / 2.0 + 44
    X1, X2 = int(max(0, cx - half)), int(min(meta["W"], cx + half))
    hh = (X2 - X1) / 1.44 / 2.0
    Y1, Y2 = int(max(0, cy - hh)), int(min(meta["H"], cy + hh))

    # 160 mm wide (6.30 in) double-column canvas
    fig = plt.figure(figsize=(6.30, 4.35), dpi=600, facecolor="white")
    bg = fig.add_axes([0, 0, 1, 1], zorder=0)
    bg.set_xlim(0, 1)
    bg.set_ylim(0, 1)
    bg.axis("off")

    # ---- Top banner containers: (a) Problem & Failure  |  (b) Virtual Tripod Solution ----
    add_card(bg, 0.008, 0.515, 0.480, 0.472, fc=TINT_BG, ec=BORDER, lw=0.80, r=0.012, z=1)
    add_card(bg, 0.512, 0.515, 0.480, 0.472, fc=TINT_BG, ec=ACCENT, lw=0.85, r=0.012, z=1)

    bg.text(0.020, 0.972, "a", fontsize=9.0, fontweight="bold", color=ACCENT, ha="left", va="top", zorder=5)
    bg.text(0.255, 0.970, "Aerial Ego-Motion Fractures Uncompensated Tracks", fontsize=6.8,
            fontweight="bold", color=INK, ha="center", va="top", zorder=5)

    bg.text(0.522, 0.972, "b", fontsize=9.0, fontweight="bold", color=ACCENT, ha="left", va="top", zorder=5)
    bg.text(0.764, 0.970, "Virtual Tripod: Shape-Preserving UC-CMC", fontsize=6.8,
            fontweight="bold", color=ACCENT, ha="center", va="top", zorder=5)

    # Panel (a) sub-axes: 3D UAV frustum + real uncompensated VisDrone frame
    ax_uav = fig.add_axes([0.018, 0.540, 0.208, 0.378], zorder=3)
    draw_uav_frustum_scene(ax_uav)
    ax_off = fig.add_axes([0.256, 0.540, 0.222, 0.352], zorder=3)
    draw_real_frame(
        ax_off, im, meta, "off", show, X1, X2, Y1, Y2,
        "VisDrone f138: No CMC", "17 IDSW in 1 frame", VERM,
        "15.8 px camera shift", "#FDE047",
    )
    add_curved_arrow(bg, 0.227, 0.728, 0.255, 0.728, rad=-0.16, lw=1.05, color=VERM, z=10, ms=5.5)

    # Panel (b) sub-axes: real compensated VisDrone frame + 3D lever-arm uncertainty geometry
    ax_sof = fig.add_axes([0.522, 0.540, 0.222, 0.352], zorder=3)
    draw_real_frame(
        ax_sof, im, meta, "sof", show, X1, X2, Y1, Y2,
        "VisDrone f138: Virtual Tripod", "0 IDSW (all kept)", TEAL,
        "dashed: warped f137 prior", "white",
    )
    ax_lev = fig.add_axes([0.774, 0.540, 0.208, 0.378], zorder=3)
    draw_lever_arm_inset(ax_lev)
    add_curved_arrow(bg, 0.745, 0.728, 0.773, 0.728, rad=0.16, lw=1.05, color=ACCENT, z=10, ms=5.5)

    # Center bridge curved arrow connecting (a) -> (b)
    add_curved_arrow(bg, 0.488, 0.745, 0.512, 0.745, rad=-0.18, lw=1.25, color=ACCENT, z=12, ms=6.2)

    # ---- Bottom quantitative panels: (c) Relative-dose IDSW curve | (d) 9x Exposure Gap ----
    vd = rel["sets"]["visdrone"]["bins"]["bytetrack"]
    ua = rel["sets"]["uavdt"]["bins"]["bytetrack"]
    gt_vd = np.array(vd["gt"], float)
    gt_ua = np.array(ua["gt"], float)
    x = np.arange(5)
    labels = ["<.05", ".05–.1", ".1–.25", ".25–.5", "≥.5"]

    axc = fig.add_axes([0.072, 0.095, 0.440, 0.352], zorder=3)
    axd = fig.add_axes([0.595, 0.095, 0.390, 0.352], zorder=3)
    S.style_axis(axc, "y")
    S.style_axis(axd, "y")

    # (c) ID switches vs relative dose
    axc.axvspan(1.5, 4.38, color=TINT_3D_F, alpha=0.38, zorder=0)
    axc.axvline(1.5, color=ACCENT, lw=0.65, ls=":", alpha=0.65, zorder=1)
    axc.text(2.95, 132, "Severe relative motion ($\\tilde{d}_t \\geq 0.1$)",
             fontsize=5.6, color=ACCENT, ha="center", va="top", fontweight="bold")

    series = [
        (vd["off"], VERM,      "o", False, "-",  "VisDrone, no CMC"),
        (ua["off"], "#A63418", "D", False, "--", "UAVDT, no CMC"),
        (vd["sof"], BLUE,      "o", True,  "-",  "VisDrone, CMC"),
        (ua["sof"], TEAL,      "D", True,  "--", "UAVDT, CMC"),
    ]
    for y, c, m, filled, ls, lab in series:
        axc.plot(x, y, ls=ls, color=c, lw=1.45, marker=m, ms=4.1 if m == "o" else 3.6,
                 mfc=c if filled else "white", mec=c, mew=1.15, zorder=3, label=lab)
    axc.set_yscale("log")
    axc.set_ylim(0.22, 168)
    axc.set_xlim(-0.32, 6.20)
    axc.set_xticks(x)
    axc.set_xticklabels(labels, fontsize=6.0)
    axc.set_xlabel("Relative ego-motion dose $\\tilde{d}_t$ (camera shift / object size)", fontsize=6.4)
    axc.set_ylabel("ID switches / 1,000 GT boxes", fontsize=6.4)

    ends = [
        ("VisDrone, no CMC", vd["off"][-1], 0.92, VERM),
        ("UAVDT, no CMC",    ua["off"][-1], 1.08, "#A63418"),
        ("UAVDT, CMC",       ua["sof"][-1], 1.24, TEAL),
        ("VisDrone, CMC",    vd["sof"][-1], 0.72, BLUE),
    ]
    for lab, yv, fac, col in ends:
        axc.annotate(lab, (4, yv), xytext=(4.15, yv * fac), fontsize=5.35, fontweight="bold",
                     color=col, va="center", ha="left", annotation_clip=False)
    axc.annotate("30×–38× surge\nwithout CMC", xy=(3.85, 58), xytext=(1.55, 42),
                 fontsize=5.2, fontweight="bold", color=VERM, ha="center", va="center",
                 arrowprops=dict(arrowstyle="-|>", color=VERM, lw=0.75, connectionstyle="arc3,rad=-0.16"))
    bg.text(0.014, 0.482, "c", fontsize=9.0, fontweight="bold", color=ACCENT, ha="left", va="top", zorder=5)
    axc.set_title("Shared Failure Mechanism Across Both Benchmarks", fontsize=6.6, fontweight="bold", color=INK, pad=4)

    # (d) Cross-benchmark exposure share + headline HOTA impact
    axd.axvspan(1.5, 4.48, color=TINT_3D_F, alpha=0.38, zorder=0)
    axd.axvline(1.5, color=ACCENT, lw=0.65, ls=":", alpha=0.65, zorder=1)
    w = 0.37
    sv = 100.0 * gt_vd / gt_vd.sum()
    su = 100.0 * gt_ua / gt_ua.sum()
    axd.bar(x - w / 2 - 0.01, sv, w, color=ACCENT, edgecolor="white", lw=0.45,
            label="VisDrone2019-MOT test-dev", zorder=3)
    axd.bar(x + w / 2 + 0.01, su, w, color="#9FB8D1", hatch="////", edgecolor="white", lw=0.45,
            label="UAVDT-M test", zorder=3)
    for i in range(2, 5):
        axd.text(x[i] - w / 2 - 0.01, sv[i] + 1.8, f"{sv[i]:.1f}", fontsize=5.1,
                 ha="center", color=ACCENT, fontweight="bold")
        axd.text(x[i] + w / 2 + 0.01, su[i] + 1.8, f"{su[i]:.1f}", fontsize=5.1,
                 ha="center", color=INK2)
    hv = 100.0 * gt_vd[2:].sum() / gt_vd.sum()
    hu = 100.0 * gt_ua[2:].sum() / gt_ua.sum()
    axd.text(2.95, 53.5,
             f"Exposure ($\\tilde{{d}}_t \\geq 0.1$): 9× gap\nVisDrone: {hv:.1f}%  (+2.2–4.7 HOTA; 51.4 cal.)\nUAVDT:    {hu:.1f}%  (TOST equiv. to 0)",
             fontsize=5.2, ha="center", va="center", color=INK, fontweight="bold",
             linespacing=1.30,
             bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=ACCENT, lw=0.65, alpha=0.95))
    axd.set_xticks(x)
    axd.set_xticklabels(labels, fontsize=6.0)
    axd.set_xlabel("Relative ego-motion dose $\\tilde{d}_t$", fontsize=6.4)
    axd.set_ylabel("Share of GT boxes (%)", fontsize=6.4)
    axd.set_ylim(0, 96)
    axd.legend(loc="upper right", fontsize=5.3, borderaxespad=0.22)
    bg.text(0.538, 0.482, "d", fontsize=9.0, fontweight="bold", color=ACCENT, ha="left", va="top", zorder=5)
    axd.set_title("Nine-Fold Exposure Gap Explains Benchmark Divergence", fontsize=6.6, fontweight="bold", color=INK, pad=4)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=600, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("WROTE", OUT)


if __name__ == "__main__":
    main()
