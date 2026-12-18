#!/usr/bin/env python3
"""Render fair, protocol-annotated literature SOTA comparison figure for IJCV.

Outputs: paper/figs/fig_sota_literature.png (600 DPI, 160 mm double-column).
"""
from __future__ import annotations

import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

import ijcv_style as S

OUT = S.OUT / "fig_sota_literature.png"


def main():
    vc = json.loads((S.DATA / "val_calibrated_sota_report.json").read_text(encoding="utf-8"))["trackers"]
    sota = json.loads((S.DATA / "sota.json").read_text(encoding="utf-8"))["vd"]["trackers"]

    fig = plt.figure(figsize=(6.30, 2.85), dpi=600, facecolor="white")
    ax1 = fig.add_axes([0.070, 0.16, 0.485, 0.72])
    ax2 = fig.add_axes([0.745, 0.16, 0.240, 0.72])
    S.style_axis(ax1, None)
    ax1.grid(True, linestyle="-", lw=0.45, color="#CBD5E1", alpha=0.55, zorder=0)
    S.style_axis(ax2, "x")

    # ---- Panel (a): MOTA vs IDF1 fair landscape ----
    ax1.add_patch(patches.Rectangle(
        (25.1, 37.0), 52.3 - 25.1, 68.3 - 37.0,
        fc="#F1F5F9", ec="#94A3B8", lw=0.65, ls="--", alpha=0.65, zorder=1,
    ))
    ax1.text(26.0, 67.3, "Published ByteTrack spread\n(6 papers: 25.1–52.3 MOTA)",
             fontsize=5.0, color="#475569", fontweight="bold", va="top", ha="left", linespacing=1.18, zorder=2)

    pub_std = [
        ("OMCTrack '24",   34.5, 50.6, (-0.7,  1.2), "right"),
        ("UAVMOT '22",     36.1, 51.0, ( 0.0, -2.2), "center"),
        ("JitTrack '26",   38.4, 53.1, (-0.8,  1.3), "right"),
        ("FOLT '23",       42.1, 56.9, (-0.9,  0.5), "right"),
        ("DroneMOT '24",   43.7, 58.6, (-1.0,  0.9), "right"),
        ("MM-Tracker '25", 44.7, 58.3, ( 0.9, -1.6), "left"),
        ("RAMOTS '24",     43.5, 61.5, (-0.9,  0.6), "right"),
        ("AMOT '26",       46.0, 61.4, ( 1.0, -0.4), "left"),
    ]
    for idx, (nm, mota, idf1, (dx, dy), ha) in enumerate(pub_std):
        ax1.scatter([mota], [idf1], s=22, marker="s", color="#64748B", edgecolor="white", lw=0.45, zorder=4,
                    label="Published UAV trackers (varied det.)" if idx == 0 else None)
        ax1.text(mota + dx, idf1 + dy, nm, fontsize=4.65, color="#334155", ha=ha, va="center", zorder=5)

    # Custom heavy detector / alt toolkit points (collision-free callouts)
    ax1.scatter([52.3, 62.4], [69.0, 68.9], s=28, marker="D", facecolors="white", edgecolors="#B45309", lw=1.05, zorder=4,
                label="Custom heavy det. / alt. toolkit")
    ax1.annotate("U2MOT '23\n(1600px YOLOX-X,\npy-motmetrics)", xy=(52.3, 69.5), xytext=(53.5, 73.8),
                 fontsize=4.5, color="#92400E", ha="center", va="center", linespacing=1.08,
                 arrowprops=dict(arrowstyle="-", color="#B45309", lw=0.55), zorder=5)
    ax1.text(62.4, 66.8, "HiMoTrack '26\n(300-ep SOFEPNet)", fontsize=4.5, color="#92400E",
             ha="center", va="top", linespacing=1.10, zorder=5)

    # Our paired zero-leakage progression on shared YOLO11l
    bt_off = sota["bytetrack"]["none"]
    bt_sof = sota["bytetrack"]["cmc"]
    bt_vc  = vc["bytetrack"]["strides"]["k1"][vc["bytetrack"]["uc_mode"]]
    bs_vc  = vc["botsort_reid"]["strides"]["k1"][vc["botsort_reid"]["uc_mode"]]
    tt_vc  = vc["tracktrack"]["strides"]["k1"][vc["tracktrack"]["uc_mode"]]

    pts = [
        (100*bt_off["MOTA"], 100*bt_off["IDF1"]),
        (100*bt_sof["MOTA"], 100*bt_sof["IDF1"]),
        (100*bt_vc["MOTA"],  100*bt_vc["IDF1"]),
        (100*bs_vc["MOTA"],  100*bs_vc["IDF1"]),
        (100*tt_vc["MOTA"],  100*tt_vc["IDF1"]),
    ]
    ax1.annotate("", xy=pts[1], xytext=pts[0],
                 arrowprops=dict(arrowstyle="-|>", color=S.BLUE, lw=1.05, shrinkA=3.2, shrinkB=3.2, mutation_scale=5.2), zorder=5)
    ax1.annotate("", xy=pts[2], xytext=pts[1],
                 arrowprops=dict(arrowstyle="-|>", color=S.TEAL, lw=1.05, shrinkA=3.2, shrinkB=3.2, mutation_scale=5.2), zorder=5)

    ax1.scatter([pts[0][0]], [pts[0][1]], s=26, marker="o", facecolors="white", edgecolors=S.VERM, lw=1.15, zorder=6,
                label="Baseline: shared YOLO11l (no CMC)")
    ax1.scatter([pts[1][0]], [pts[1][1]], s=28, marker="o", color=S.BLUE, edgecolor="white", lw=0.45, zorder=6,
                label="Ours: shared YOLO11l + SOF sim.")
    ax1.scatter([pts[2][0], pts[3][0]], [pts[2][1], pts[3][1]],
                s=34, marker="^", color=S.TEAL, edgecolor="white", lw=0.45, zorder=7,
                label="Ours: val-calibrated + UC-CMC")
    ax1.scatter([pts[4][0]], [pts[4][1]], s=66, marker="*", color=S.NAVY, edgecolor="white", lw=0.45, zorder=8)

    ax1.annotate("TrackTrack+R+UC (Ours)\n(51.4 HOTA, 65.3 IDF1)", xy=pts[4],
                 xytext=(36.2, 73.2), fontsize=4.8, fontweight="bold", color=S.NAVY, ha="center", va="center",
                 arrowprops=dict(arrowstyle="-|>", color=S.NAVY, lw=0.75, connectionstyle="arc3,rad=-0.15"), zorder=9)
    ax1.annotate("BoT-SORT+R+UC (Ours)\n(51.0 HOTA, 47.5 MOTA)", xy=pts[3],
                 xytext=(57.8, 57.5), fontsize=4.7, fontweight="bold", color=S.TEAL, ha="center", va="center",
                 arrowprops=dict(arrowstyle="-|>", color=S.TEAL, lw=0.75, connectionstyle="arc3,rad=0.18"), zorder=9)

    ax1.set_xlim(23.5, 67.5)
    ax1.set_ylim(35.5, 78.2)
    ax1.set_xlabel("VisDrone2019-MOT test-dev MOTA (%)", fontsize=6.4)
    ax1.set_ylabel("IDF1 (%)", fontsize=6.4)
    ax1.set_title("Cross-Paper MOTA–IDF1 Landscape (Protocol-Annotated)", fontsize=6.5, color=S.NAVY, pad=4)
    ax1.legend(loc="lower right", fontsize=4.55, frameon=True, facecolor="white", edgecolor=S.BORDER,
               handletextpad=0.22, borderaxespad=0.22, labelspacing=0.25)
    fig.text(0.012, 0.925, "a", fontsize=9.0, fontweight="bold", color=S.NAVY)

    # ---- Panel (b): Official HOTA comparison ----
    bars = [
        ("TrackTrack+R+UC (Ours)", 100*tt_vc["HOTA"],  S.NAVY),
        ("BoT-SORT+R+UC (Ours)",   100*bs_vc["HOTA"],  S.TEAL),
        ("ByteTrack+UC (Ours)",    100*bt_vc["HOTA"],  S.TEAL),
        ("RAMOTS '24 (YOLOv8l)",   48.1,               "#94A3B8"),
        ("ByteTrack+SOF (Ours)",   100*bt_sof["HOTA"], S.BLUE),
        ("ByteTrack (no CMC)",     100*bt_off["HOTA"], S.VERM),
        ("OMCTrack '24 (v8-s)",    43.3,               "#94A3B8"),
    ]
    y = np.arange(len(bars))[::-1]
    vals = [b[1] for b in bars]
    cols = [b[2] for b in bars]
    labs = [b[0] for b in bars]

    ax2.barh(y, vals, height=0.58, color=cols, edgecolor="white", lw=0.45, alpha=0.92, zorder=3)
    for yi, v, col in zip(y, vals, cols):
        ax2.text(v + 0.35, yi, f"{v:.1f}", fontsize=5.4, fontweight="bold",
                 color=S.NAVY if col != "#94A3B8" else "#475569", va="center", ha="left")
    ax2.axvline(48.1, color="#64748B", lw=0.75, ls=":", zorder=2)
    ax2.text(48.4, 0.05, "Best published\nHOTA (48.1)", fontsize=4.65, color="#475569",
             ha="left", va="bottom", linespacing=1.10)
    ax2.set_yticks(y)
    ax2.set_yticklabels(labs, fontsize=5.3)
    ax2.set_xlim(38.0, 54.8)
    ax2.set_ylim(-0.6, len(bars) - 0.35)
    ax2.set_xlabel("VisDrone test-dev HOTA (%)", fontsize=6.4)
    ax2.set_title("Published HOTA vs. Virtual Tripod (Ours)", fontsize=6.4, color=S.NAVY, pad=4)
    fig.text(0.585, 0.925, "b", fontsize=9.0, fontweight="bold", color=S.NAVY)

    fig.savefig(OUT, dpi=600, bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)
    print("WROTE", OUT)


if __name__ == "__main__":
    main()
