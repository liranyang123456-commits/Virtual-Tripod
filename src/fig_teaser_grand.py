#!/usr/bin/env python3
"""Render Figure 1: Clean, publication-grade IJCV double-column teaser (160 mm).

Design principles (anti-infographic / classic IJCV empirical plate):
  - Pure white canvas, crisp rectilinear frames, zero rounded SaaS cards or cartoon icons
  - Strictly orthogonal (horizontal / vertical / 90-deg) arrows and callout leaders everywhere
  - High-resolution real VisDrone tracking comparison (f137 -> f138, 15.8 px shift,
    17 ID switches -> 0 ID switches) paired with an engineering-style lever-arm geometry
    diagram and cross-benchmark relative-dose quantitative panels
  - Restrained academic palette (steel navy, crisp blue, muted brick-red for failure only)

Output: paper/figs/fig_teaser_unified.png (600 DPI)
"""
from __future__ import annotations

import json
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.patheffects as pe
from matplotlib.patches import FancyArrowPatch
import numpy as np

import ijcv_style as S

DATA = S.DATA
VIS = S.VIS
OUT = S.OUT / "fig_teaser_unified.png"

NAVY   = "#1B365D"
BLUE   = "#1D5FA7"
TEAL   = "#0F766E"
RED    = "#C0392B"
INK    = "#1E293B"
INK2   = "#475569"
BORDER = "#94A3B8"
SOFT   = "#F1F5F9"


def add_straight_arrow(ax, x1, y1, x2, y2, lw=1.05, color=NAVY, ls="-", ms=6.0, style="-|>", z=10):
    """Strictly horizontal or vertical arrow."""
    a = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=f"{style},head_length={ms*0.62},head_width={ms*0.34}",
        color=color, linewidth=lw, linestyle=ls, zorder=z,
        shrinkA=0.5, shrinkB=0.5,
    )
    ax.add_patch(a)
    return a


def add_ortho_leader(ax, pts, lw=0.85, color=NAVY, ls="-", ms=5.0, z=9):
    """Strictly horizontal/vertical 90-degree polyline ending with a crisp arrowhead."""
    if len(pts) > 2:
        ax.plot([p[0] for p in pts[:-1]], [p[1] for p in pts[:-1]],
                color=color, lw=lw, ls=ls, solid_joinstyle="miter", zorder=z)
    a = FancyArrowPatch(
        pts[-2], pts[-1],
        arrowstyle=f"-|>,head_length={ms*0.58},head_width={ms*0.32}",
        color=color, linewidth=lw, linestyle=ls, zorder=z,
        shrinkA=0.0, shrinkB=0.5,
    )
    ax.add_patch(a)
    return a


def draw_real_panel(ax, im, meta, arm, show, X1, X2, Y1, Y2, title, stat_txt, stat_col, foot_txt):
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
        sp.set_visible(True)
        sp.set_edgecolor("#334155")
        sp.set_linewidth(0.85)

    stroke = [pe.withStroke(linewidth=1.55, foreground="black")]
    for g in show:
        if arm == "off":
            p = np.asarray(meta["off_prev"][str(g)][1], float)
            pid0, pid1, b = meta["off_prev"][str(g)][0], meta["off_curr"][str(g)][0], np.asarray(meta["off_curr"][str(g)][1], float)
        else:
            p = warp_box(np.asarray(meta["sof_prev"][str(g)][1], float), W3)
            pid0, pid1, b = meta["sof_prev"][str(g)][0], meta["sof_curr"][str(g)][0], np.asarray(meta["sof_curr"][str(g)][1], float)

        # Prior box (white dashed)
        ax.add_patch(patches.Rectangle(
            (p[0] - X1, p[1] - Y1), p[2] - p[0], p[3] - p[1],
            fill=False, lw=0.95, ls=(0, (2.5, 1.5)), ec="white", zorder=5,
        ))
        kept = (pid0 == pid1)
        col = "#38BDF8" if kept else "#F87171"
        ax.add_patch(patches.Rectangle(
            (b[0] - X1, b[1] - Y1), b[2] - b[0], b[3] - b[1],
            fill=False, lw=1.35, ec=col, zorder=7,
        ))
        lbl = f"#{pid1 % 1000000}" if kept else f"{pid0 % 1000000}→{pid1 % 1000000}"
        ax.text(b[0] - X1, b[3] - Y1 + 2.2, lbl,
                color="white" if kept else "#FEF08A",
                fontsize=5.4, fontweight="bold", ha="left", va="top",
                path_effects=stroke, zorder=9)

    ax.set_title(title, fontsize=6.6, fontweight="bold", color=INK, pad=4)
    # Crisp rectilinear dark translucent labels (classic journal look, no rounded badges)
    ax.text(0.025, 0.96, stat_txt, transform=ax.transAxes, fontsize=5.35, fontweight="bold",
            color="white", ha="left", va="top", zorder=11,
            bbox=dict(boxstyle="square,pad=0.22", fc=stat_col, ec="none", alpha=0.90))
    ax.text(0.975, 0.04, foot_txt, transform=ax.transAxes, fontsize=5.0, fontweight="bold",
            color="white", ha="right", va="bottom", zorder=11,
            bbox=dict(boxstyle="square,pad=0.20", fc="#0F172A", ec="none", alpha=0.82))


def draw_geometry_panel(ax):
    """Clean technical coordinate diagram of lever-arm variance (strictly orthogonal annotations)."""
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.8)
    ax.set_facecolor("white")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor("#334155")
        sp.set_linewidth(0.85)

    # Subtle rectilinear image-plane grid
    for gx in (2, 4, 6, 8):
        ax.axvline(gx, color="#E2E8F0", lw=0.45, zorder=0)
    for gy in (1.7, 3.4, 5.1):
        ax.axhline(gy, color="#E2E8F0", lw=0.45, zorder=0)

    # Static inliers (clean engineering crosses), avoiding label zones
    rng = np.random.default_rng(19)
    pts_in = []
    while len(pts_in) < 16:
        px, py = rng.uniform(0.7, 9.3), rng.uniform(1.1, 5.4)
        if (px < 2.6 and py < 2.3) or (2.4 < px < 6.8 and py > 4.9) or (4.5 < px < 9.5 and py < 1.3):
            continue
        pts_in.append((px, py))
    ix, iy = zip(*pts_in)
    ax.scatter(ix, iy, s=11, marker="+", color="#64748B", lw=0.65, alpha=0.65, zorder=2)

    cx, cy = 2.85, 3.35
    ax.axhline(cy, color="#94A3B8", lw=0.6, ls=":", zorder=1)
    ax.axvline(cx, color="#94A3B8", lw=0.6, ls=":", zorder=1)
    ax.scatter([cx], [cy], s=26, marker="s", color=NAVY, edgecolor="white", lw=0.5, zorder=6)
    # Orthogonal leader to inlier centroid
    add_ortho_leader(ax, [(1.65, 1.35), (2.85, 1.35), (2.85, 3.12)], lw=0.75, color=NAVY, ms=4.5)
    ax.text(1.42, 1.35, "Inlier\ncentroid", fontsize=4.8, fontweight="bold", color=NAVY,
            ha="center", va="center", linespacing=1.08,
            bbox=dict(boxstyle="square,pad=0.14", fc="white", ec="none"))

    # Near-centroid target: tight gate
    ax.add_patch(patches.Rectangle((3.70, 4.15), 0.94, 0.70, fc="#CBDCEB", ec=NAVY, lw=0.85, zorder=5))
    ax.add_patch(patches.Rectangle((3.55, 4.00), 1.24, 1.00, fill=False, ec=TEAL, lw=0.90, ls="--", zorder=6))
    add_ortho_leader(ax, [(4.17, 5.75), (4.17, 5.05)], lw=0.75, color=TEAL, ms=4.5)
    ax.text(4.35, 5.90, "Near center: tight gate", fontsize=4.8, fontweight="bold", color=TEAL,
            ha="center", va="bottom")

    # Peripheral target: wider radial gate with orthogonal dx, dy lever-arm bracket
    tx, ty = 7.75, 2.20
    ax.add_patch(patches.Rectangle((tx - 0.46, ty - 0.34), 0.92, 0.68, fc="#94B8D7", ec=NAVY, lw=0.85, zorder=5))
    ax.add_patch(patches.Rectangle((tx - 0.88, ty - 0.70), 1.76, 1.40, fc="#E6F4F1", ec=TEAL, lw=0.95, ls="--", alpha=0.65, zorder=4))
    # Orthogonal lever-arm projection (horizontal then vertical)
    ax.plot([cx, tx], [cy, cy], color=NAVY, lw=0.85, ls="-", zorder=3)
    ax.plot([tx, tx], [cy, ty + 0.34], color=NAVY, lw=0.85, ls="-", zorder=3)
    ax.text(6.45, 3.55, "Lever-arm offset", fontsize=4.7, fontweight="bold", color=NAVY, ha="center", va="bottom",
            bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.90))

    add_ortho_leader(ax, [(7.75, 0.78), (7.75, 1.46)], lw=0.75, color=TEAL, ms=4.5)
    ax.text(6.95, 0.60, "Periphery: wider calibrated gate", fontsize=4.7, fontweight="bold", color=TEAL,
            ha="center", va="top")

    ax.set_title("UC-CMC Spatial Uncertainty Geometry", fontsize=6.5, fontweight="bold", color=INK, pad=4)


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

    # Pure white 160 mm double-column plate (clean 2-row empirical layout)
    fig = plt.figure(figsize=(6.30, 4.10), dpi=600, facecolor="white")
    bg = fig.add_axes([0, 0, 1, 1], zorder=0)
    bg.set_xlim(0, 1)
    bg.set_ylim(0, 1)
    bg.axis("off")

    # ---- Top Row: (a) No CMC  --->  (b) Virtual Tripod  --->  (c) UC-CMC Geometry ----
    # Clean 3-column horizontal flow connected by strictly horizontal arrows
    ax_a = fig.add_axes([0.015, 0.565, 0.295, 0.365], zorder=3)
    ax_b = fig.add_axes([0.355, 0.565, 0.295, 0.365], zorder=3)
    ax_c = fig.add_axes([0.695, 0.565, 0.295, 0.365], zorder=3)

    draw_real_panel(
        ax_a, im, meta, "off", show, X1, X2, Y1, Y2,
        "No CMC (VisDrone f138)", "17 IDSW in 1 frame", RED,
        "15.8 px shift | dashed: f137 prior",
    )
    draw_real_panel(
        ax_b, im, meta, "sof", show, X1, X2, Y1, Y2,
        "Virtual Tripod (Exact Similarity)", "0 IDSW (all kept)", TEAL,
        "dashed: warped f137 prior",
    )
    draw_geometry_panel(ax_c)

    # Strictly horizontal arrows connecting top panels
    add_straight_arrow(bg, 0.313, 0.748, 0.352, 0.748, lw=1.15, color=NAVY, ms=6.2)
    add_straight_arrow(bg, 0.653, 0.748, 0.692, 0.748, lw=1.15, color=NAVY, ms=6.2)

    # Subtle horizontal divider separating qualitative top row from quantitative bottom row
    bg.plot([0.015, 0.990], [0.515, 0.515], color="#CBD5E1", lw=0.65, zorder=2)

    # Bold Nature/IJCV lowercase panel labels (a, b, c, d, e)
    bg.text(0.010, 0.978, "a", fontsize=9.2, fontweight="bold", color=NAVY, ha="left", va="top")
    bg.text(0.350, 0.978, "b", fontsize=9.2, fontweight="bold", color=NAVY, ha="left", va="top")
    bg.text(0.690, 0.978, "c", fontsize=9.2, fontweight="bold", color=NAVY, ha="left", va="top")

    # ---- Bottom Row: (d) Relative-dose IDSW curve | (e) 9x Exposure Gap ----
    vd = rel["sets"]["visdrone"]["bins"]["bytetrack"]
    ua = rel["sets"]["uavdt"]["bins"]["bytetrack"]
    gt_vd = np.array(vd["gt"], float)
    gt_ua = np.array(ua["gt"], float)
    x = np.arange(5)
    labels = ["<.05", ".05–.1", ".1–.25", ".25–.5", "≥.5"]

    axd = fig.add_axes([0.078, 0.105, 0.435, 0.345], zorder=3)
    axe = fig.add_axes([0.598, 0.105, 0.388, 0.345], zorder=3)
    S.style_axis(axd, "y")
    S.style_axis(axe, "y")

    # (d) Shared mechanism curve
    axd.axvspan(1.5, 4.36, color=SOFT, alpha=0.95, zorder=0)
    axd.axvline(1.5, color=BORDER, lw=0.75, ls="--", zorder=1)
    axd.text(2.93, 136, "High relative dose ($\\tilde{d}_t \\geq 0.1$)",
             fontsize=5.5, color=NAVY, ha="center", va="top", fontweight="bold")

    series = [
        (vd["off"], RED,       "o", False, "-",  "VisDrone, no CMC"),
        (ua["off"], "#8E241C", "D", False, "--", "UAVDT, no CMC"),
        (vd["sof"], BLUE,      "o", True,  "-",  "VisDrone, CMC"),
        (ua["sof"], TEAL,      "D", True,  "--", "UAVDT, CMC"),
    ]
    for y, c, m, filled, ls, lab in series:
        axd.plot(x, y, ls=ls, color=c, lw=1.45, marker=m, ms=4.1 if m == "o" else 3.6,
                 mfc=c if filled else "white", mec=c, mew=1.15, zorder=3, label=lab)
    axd.set_yscale("log")
    axd.set_ylim(0.22, 175)
    axd.set_xlim(-0.32, 6.25)
    axd.set_xticks(x)
    axd.set_xticklabels(labels, fontsize=6.0)
    axd.set_xlabel("Relative ego-motion dose $\\tilde{d}_t$ (camera shift / object size)", fontsize=6.4)
    axd.set_ylabel("ID switches / 1,000 GT boxes", fontsize=6.4)

    # Direct end labels
    ends = [
        ("VisDrone, no CMC", vd["off"][-1], 0.94, RED),
        ("UAVDT, no CMC",    ua["off"][-1], 1.06, "#8E241C"),
        ("UAVDT, CMC",       ua["sof"][-1], 1.24, TEAL),
        ("VisDrone, CMC",    vd["sof"][-1], 0.72, BLUE),
    ]
    for lab, yv, fac, col in ends:
        axd.annotate(lab, (4, yv), xytext=(4.15, yv * fac), fontsize=5.3, fontweight="bold",
                     color=col, va="center", ha="left", annotation_clip=False)

    # Strictly vertical bracket arrow showing 95% drop on VisDrone at >=0.5
    axd.annotate("", xy=(3.72, vd["sof"][-1]), xytext=(3.72, vd["off"][-1]),
                 arrowprops=dict(arrowstyle="<->", color=NAVY, lw=0.85, shrinkA=1.5, shrinkB=1.5, mutation_scale=5.5),
                 zorder=6)
    axd.plot([3.72, 4.0], [vd["off"][-1], vd["off"][-1]], color=BORDER, lw=0.55, ls=":", zorder=2)
    axd.plot([3.72, 4.0], [vd["sof"][-1], vd["sof"][-1]], color=BORDER, lw=0.55, ls=":", zorder=2)
    axd.text(2.35, 42.0, "30×–38× surge\nwithout CMC", fontsize=5.15, fontweight="bold",
             color=RED, ha="center", va="center", linespacing=1.15)
    axd.plot([3.05, 3.72], [42.0, 42.0], color=RED, lw=0.65, ls=":", zorder=5)

    bg.text(0.010, 0.495, "d", fontsize=9.2, fontweight="bold", color=NAVY, ha="left", va="top")
    axd.set_title("Shared Failure Mechanism Across Benchmarks", fontsize=6.6, fontweight="bold", color=INK, pad=4)

    # (e) Exposure share bar chart
    axe.axvspan(1.5, 4.48, color=SOFT, alpha=0.95, zorder=0)
    axe.axvline(1.5, color=BORDER, lw=0.75, ls="--", zorder=1)
    w = 0.37
    sv = 100.0 * gt_vd / gt_vd.sum()
    su = 100.0 * gt_ua / gt_ua.sum()
    axe.bar(x - w / 2 - 0.01, sv, w, color=NAVY, edgecolor="white", lw=0.45,
            label="VisDrone2019-MOT test-dev", zorder=3)
    axe.bar(x + w / 2 + 0.01, su, w, color="#9FB8D1", hatch="////", edgecolor="white", lw=0.45,
            label="UAVDT-M test", zorder=3)
    for i in range(2, 5):
        axe.text(x[i] - w / 2 - 0.01, sv[i] + 1.8, f"{sv[i]:.1f}", fontsize=5.1,
                 ha="center", color=NAVY, fontweight="bold")
        axe.text(x[i] + w / 2 + 0.01, su[i] + 1.8, f"{su[i]:.1f}", fontsize=5.1,
                 ha="center", color=INK2)
    hv = 100.0 * gt_vd[2:].sum() / gt_vd.sum()
    hu = 100.0 * gt_ua[2:].sum() / gt_ua.sum()
    # Crisp square-corner white annotation box
    axe.text(2.96, 53.0,
             f"Exposure ($\\tilde{{d}}_t \\geq 0.1$): 9× disparity\nVisDrone: {hv:.1f}%  (+2.2–4.7 HOTA; 51.4 cal.)\nUAVDT:    {hu:.1f}%  (TOST equiv. to 0)",
             fontsize=5.15, ha="center", va="center", color=INK, fontweight="bold",
             linespacing=1.30,
             bbox=dict(boxstyle="square,pad=0.30", fc="white", ec="#334155", lw=0.65, alpha=0.96))
    axe.set_xticks(x)
    axe.set_xticklabels(labels, fontsize=6.0)
    axe.set_xlabel("Relative ego-motion dose $\\tilde{d}_t$", fontsize=6.4)
    axe.set_ylabel("Share of GT boxes (%)", fontsize=6.4)
    axe.set_ylim(0, 96)
    axe.legend(loc="upper right", fontsize=5.3, borderaxespad=0.22)
    bg.text(0.535, 0.495, "e", fontsize=9.2, fontweight="bold", color=NAVY, ha="left", va="top")
    axe.set_title("Nine-Fold Exposure Gap Explains Benchmark Divergence", fontsize=6.6, fontweight="bold", color=INK, pad=4)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=600, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("WROTE", OUT)


if __name__ == "__main__":
    main()
