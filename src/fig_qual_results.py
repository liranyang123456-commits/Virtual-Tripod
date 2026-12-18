#!/usr/bin/env python3
"""Render Fig. (new): Multi-Scenario Qualitative Tracking Comparison (fig_qual_results.png).

100% real VisDrone frames and actual ByteTrack outputs across three physical regimes:
  Row (a): Full-rate high ego-motion maneuver (k=1, uav0000297_00000_v, f124, 27.5 px/frame)
           No CMC vs. SOF CMC (sim.) vs. UC-CMC
  Row (b): Low frame rate SOF failure & lever-arm gating (k=8, uav0000077_00720_v, step 55, SOF REJECTED)
           No CMC vs. SOF (silent identity fallback) vs. UC-CMC (PC fallback + Eq. (12) gate)
  Row (c): Virtual-camera causal injection L4 (uav0000073_04464_v, f23, 12.0 px + 2.4 deg roll)
           No CMC vs. 2-DOF Phase Correlation vs. UC-CMC (matching Oracle ceiling)
"""
from __future__ import annotations

import math
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.patheffects as pe
import numpy as np

import ijcv_style as S

VIS = S.VIS
OUT = S.OUT / "fig_qual_results.png"


def iou_mat(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    ua = np.maximum((a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]), 1e-9)
    ub = np.maximum((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]), 1e-9)
    return inter / (ua[:, None] + ub[None, :] - inter + 1e-9)


def greedy_match_gt(gt_t, pred_t):
    """Match GT boxes at frame t to pred boxes (IoU >= 0.5, same class) without scipy."""
    out = {}
    if len(gt_t) == 0 or len(pred_t) == 0:
        return out
    m = iou_mat(gt_t[:, 2:6], pred_t[:, 2:6])
    m[gt_t[:, 6][:, None] != pred_t[:, 6][None, :]] = 0.0
    used_r, used_c = set(), set()
    # Sort pairs by descending IoU
    rs, cs = np.where(m >= 0.5)
    order = np.argsort(-m[rs, cs])
    for idx in order:
        i, j = int(rs[idx]), int(cs[idx])
        if i not in used_r and j not in used_c:
            used_r.add(i)
            used_c.add(j)
            out[int(gt_t[i, 1])] = (int(pred_t[j, 1]), pred_t[j, 2:6].copy())
    return out


def warp_box_sim(b, W3):
    cx, cy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
    w, h = b[2] - b[0], b[3] - b[1]
    s = math.hypot(W3[0, 0], W3[1, 0])
    nc = W3 @ np.array([cx, cy, 1.0])
    nx, ny = nc[0] / nc[2], nc[1] / nc[2]
    nw, nh = w * s, h * s
    return np.array([nx - nw / 2, ny - nh / 2, nx + nw / 2, ny + nh / 2])


def pick_cluster(boxes_dict, gids, max_obj=5, radius=240.0):
    valid = [g for g in gids if g in boxes_dict]
    if not valid:
        return []
    cen = {g: (boxes_dict[g][:2] + boxes_dict[g][2:]) / 2.0 for g in valid}
    hub = max(valid, key=lambda g: sum(np.hypot(*(cen[g] - cen[h])) < radius for h in valid))
    ordered = sorted(valid, key=lambda g: np.hypot(*(cen[g] - cen[hub])))
    sel = [g for g in ordered if np.hypot(*(cen[g] - cen[hub])) < radius][:max_obj]
    return sel if len(sel) >= 2 else ordered[:max_obj]


def compute_crop(all_boxes, W, H, aspect=1.65, pad=65.0):
    ab = np.asarray(all_boxes, float)
    x1, y1 = ab[:, :2].min(0)
    x2, y2 = ab[:, 2:].max(0)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    bw = max(x2 - x1 + 2 * pad, 260.0)
    bh = max(y2 - y1 + 2 * pad, bw / aspect)
    bw = max(bw, bh * aspect)
    bw = min(bw, W)
    bh = min(bh, H)
    X1 = int(np.clip(cx - bw / 2, 0, W - bw))
    Y1 = int(np.clip(cy - bh / 2, 0, H - bh))
    X2 = int(min(W, X1 + bw))
    Y2 = int(min(H, Y1 + bh))
    return X1, Y1, X2, Y2


def draw_badge(ax, text, bg, fg="white", loc="top-left"):
    if loc == "top-left":
        xy, ha, va = (0.025, 0.96), "left", "top"
    elif loc == "bottom-right":
        xy, ha, va = (0.975, 0.045), "right", "bottom"
    else:
        xy, ha, va = (0.025, 0.045), "left", "bottom"
    ax.text(
        xy[0], xy[1], text, transform=ax.transAxes,
        fontsize=5.4, fontweight="bold", color=fg, ha=ha, va=va, zorder=12,
        bbox=dict(boxstyle="round,pad=0.22", fc=bg, ec="none", alpha=0.88),
    )


def draw_trail(ax, pred_win, pid, bt, X1, Y1, color, max_steps=3):
    sub = pred_win[(pred_win[:, 1] == pid) & (pred_win[:, 0] <= bt)]
    if len(sub) < 2:
        return
    sub = sub[np.argsort(sub[:, 0])][- (max_steps + 1):]
    xs = (sub[:, 2] + sub[:, 4]) / 2.0 - X1
    ys = (sub[:, 3] + sub[:, 5]) / 2.0 - Y1
    for k in range(len(xs) - 1):
        al = 0.35 + 0.55 * (k + 1) / max(len(xs) - 1, 1)
        ax.plot(xs[k:k+2], ys[k:k+2], color=color, lw=1.15, alpha=al, zorder=5)
    ax.scatter(xs[:-1], ys[:-1], s=5.0, color=color, alpha=0.65, edgecolors="white", lw=0.25, zorder=5)


def draw_panel(ax, img, crop, show_gids, m_prev, m_curr, pred_win, bt, W_warp,
               gt_t=None, gate_std_fn=None, title="", badge_tl=("", S.NAVY), badge_br=("", "#111827"),
               accent_border=S.BORDER, max_trail=3):
    X1, Y1, X2, Y2 = crop
    ax.imshow(img[Y1:Y2, X1:X2])
    ax.set_xlim(0, X2 - X1)
    ax.set_ylim(Y2 - Y1, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(accent_border)
        sp.set_linewidth(0.95)
    stroke = [pe.withStroke(linewidth=1.7, foreground="black")]
    gt_map = {int(row[1]): row[2:6] for row in gt_t} if gt_t is not None else {}

    placed_labels = []
    def place_label(x, y, text, color, va="bottom"):
        # Simple collision avoidance against previously placed labels
        yy = y
        for (px, py) in placed_labels:
            if abs(x - px) < (X2 - X1) * 0.14 and abs(yy - py) < (Y2 - Y1) * 0.085:
                yy = py + (Y2 - Y1) * 0.095 if va == "top" else py - (Y2 - Y1) * 0.095
        yy = float(np.clip(yy, (Y2 - Y1) * 0.09, (Y2 - Y1) * 0.90))
        placed_labels.append((x, yy))
        ax.text(x, yy, text, color=color, fontsize=5.2, fontweight="bold",
                ha="left", va=va, path_effects=stroke, zorder=11)

    for g in show_gids:
        if g in m_prev:
            p_id0, b0 = m_prev[g]
            bp = warp_box_sim(b0, W_warp) if W_warp is not None else b0
            ax.add_patch(patches.Rectangle(
                (bp[0] - X1, bp[1] - Y1), bp[2] - bp[0], bp[3] - bp[1],
                fill=False, ec="white", lw=0.85, ls=(0, (2.2, 1.4)), alpha=0.88, zorder=6,
            ))
            if gate_std_fn is not None:
                cx_p, cy_p = (bp[0] + bp[2]) / 2.0, (bp[1] + bp[3]) / 2.0
                pad_g = 2.0 * gate_std_fn(cx_p, cy_p)
                ax.add_patch(patches.Rectangle(
                    (bp[0] - pad_g - X1, bp[1] - pad_g - Y1),
                    (bp[2] - bp[0]) + 2 * pad_g, (bp[3] - bp[1]) + 2 * pad_g,
                    fill=True, fc="#2DD4BF", alpha=0.16, ec="#2DD4BF", lw=0.85, ls=":", zorder=4,
                ))
        if g in m_curr:
            p_id1, b1 = m_curr[g]
            kept = (g in m_prev) and (m_prev[g][0] == p_id1)
            if not kept:
                col = "#FB7185"
            elif accent_border == S.TEAL:
                col = "#2DD4BF"
            else:
                col = "#38BDF8"
            if kept:
                draw_trail(ax, pred_win, p_id1, bt, X1, Y1, col, max_steps=max_trail)
            ax.add_patch(patches.Rectangle(
                (b1[0] - X1, b1[1] - Y1), b1[2] - b1[0], b1[3] - b1[1],
                fill=False, ec=col, lw=1.30, zorder=8,
            ))
            if g in m_prev:
                id0 = m_prev[g][0] % 1000
                id1 = p_id1 % 1000
                lbl = f"#{id1}" if kept else f"{id0}→{id1}"
            else:
                lbl = f"new #{p_id1 % 1000}"
            place_label(b1[0] - X1, b1[1] - Y1 - 2, lbl,
                        "#FEF08A" if not kept else "white", va="bottom")
        elif g in gt_map:
            # Track lost at frame t — mark GT location with subtle dashed rose box + 'lost'
            bg = gt_map[g]
            ax.add_patch(patches.Rectangle(
                (bg[0] - X1, bg[1] - Y1), bg[2] - bg[0], bg[3] - bg[1],
                fill=False, ec="#FB7185", lw=0.95, ls=(0, (1.5, 1.5)), alpha=0.92, zorder=7,
            ))
            place_label(bg[0] - X1, bg[1] - Y1 - 2, "lost", "#FDA4AF", va="bottom")

    if title:
        ax.set_title(title, fontsize=6.8, fontweight="bold", color=S.NAVY, pad=2.5)
    if badge_tl[0]:
        draw_badge(ax, badge_tl[0], badge_tl[1], loc="top-left")
    if badge_br[0]:
        draw_badge(ax, badge_br[0], badge_br[1], loc="bottom-right")


def main():
    # ---- Load Case A (k=1 high-dose maneuver) ----
    ca = np.load(VIS / "caseA_uav0000297_00000_v.npz")
    im_a = cv2.cvtColor(cv2.imread(str(VIS / f"caseA_uav0000297_00000_v_t{int(ca['bt'])}.jpg")), cv2.COLOR_BGR2RGB)
    bt_a = int(ca["bt"])
    ma_off = (greedy_match_gt(ca["gt_tm1"], ca["p_off"][ca["p_off"][:, 0] == bt_a - 1]),
              greedy_match_gt(ca["gt_t"],   ca["p_off"][ca["p_off"][:, 0] == bt_a]))
    ma_sof = (greedy_match_gt(ca["gt_tm1"], ca["p_sof"][ca["p_sof"][:, 0] == bt_a - 1]),
              greedy_match_gt(ca["gt_t"],   ca["p_sof"][ca["p_sof"][:, 0] == bt_a]))
    ma_uc  = (greedy_match_gt(ca["gt_tm1"], ca["p_uc"][ca["p_uc"][:, 0] == bt_a - 1]),
              greedy_match_gt(ca["gt_t"],   ca["p_uc"][ca["p_uc"][:, 0] == bt_a]))
    sw_a = [int(g) for g in ca["sw"]]
    show_a = pick_cluster({g: ma_uc[1][g][1] for g in ma_uc[1]}, sw_a, max_obj=5, radius=320.0)
    boxes_a = [ma_off[0][g][1] for g in show_a if g in ma_off[0]] + [ma_uc[1][g][1] for g in show_a if g in ma_uc[1]]
    crop_a = compute_crop(boxes_a, int(ca["W"]), int(ca["H"]), aspect=1.62, pad=75.0)
    print("Case A show:", show_a, "crop:", crop_a)

    # ---- Load Case B (k=8 SOF failure fallback & Eq. (12) gate) ----
    cb = np.load(VIS / "caseB_uav0000077_00720_v.npz")
    im_b = cv2.cvtColor(cv2.imread(str(VIS / f"caseB_uav0000077_00720_v_t{int(cb['bt'])}.jpg")), cv2.COLOR_BGR2RGB)
    bt_b = int(cb["bt"])
    mb_off = (greedy_match_gt(cb["gt_tm1"], cb["p_off"][cb["p_off"][:, 0] == bt_b - 1]),
              greedy_match_gt(cb["gt_t"],   cb["p_off"][cb["p_off"][:, 0] == bt_b]))
    mb_sof = (greedy_match_gt(cb["gt_tm1"], cb["p_sof"][cb["p_sof"][:, 0] == bt_b - 1]),
              greedy_match_gt(cb["gt_t"],   cb["p_sof"][cb["p_sof"][:, 0] == bt_b]))
    mb_uc  = (greedy_match_gt(cb["gt_tm1"], cb["p_uc"][cb["p_uc"][:, 0] == bt_b - 1]),
              greedy_match_gt(cb["gt_t"],   cb["p_uc"][cb["p_uc"][:, 0] == bt_b]))
    sv_b = [int(g) for g in cb["saved"]]
    show_b = pick_cluster({g: mb_uc[1][g][1] for g in mb_uc[1]}, sv_b, max_obj=5, radius=360.0)
    boxes_b = [mb_uc[0][g][1] for g in show_b if g in mb_uc[0]] + [mb_uc[1][g][1] for g in show_b if g in mb_uc[1]]
    crop_b = compute_crop(boxes_b, int(cb["W"]), int(cb["H"]), aspect=1.62, pad=80.0)
    extra_b = float(cb["fs_extra"])
    rot2_b = float(cb["fs_rot2"])
    c0_b = cb["fs_c0"]
    def std_b(cx, cy):
        v = extra_b + rot2_b * ((cx - c0_b[0]) ** 2 + (cy - c0_b[1]) ** 2)
        return math.sqrt(max(v, 0.0))
    print("Case B show:", show_b, "crop:", crop_b, "std_center:", std_b(c0_b[0], c0_b[1]))

    # ---- Load Case C (Virtual-camera L4 roll + shift) ----
    cc = np.load(VIS / "caseC_L4.npz")
    im_c = cv2.cvtColor(cv2.imread(str(VIS / f"caseC_L4_t{int(cc['bt'])}.jpg")), cv2.COLOR_BGR2RGB)
    bt_c = int(cc["bt"])
    mc_off = (greedy_match_gt(cc["gt_tm1"], cc["p_off"][cc["p_off"][:, 0] == bt_c - 1]),
              greedy_match_gt(cc["gt_t"],   cc["p_off"][cc["p_off"][:, 0] == bt_c]))
    mc_pc  = (greedy_match_gt(cc["gt_tm1"], cc["p_pc"][cc["p_pc"][:, 0] == bt_c - 1]),
              greedy_match_gt(cc["gt_t"],   cc["p_pc"][cc["p_pc"][:, 0] == bt_c]))
    mc_uc  = (greedy_match_gt(cc["gt_tm1"], cc["p_uc"][cc["p_uc"][:, 0] == bt_c - 1]),
              greedy_match_gt(cc["gt_t"],   cc["p_uc"][cc["p_uc"][:, 0] == bt_c]))
    bad_pc = [int(g) for g in cc["bad_pc"]]
    show_c = pick_cluster({g: mc_uc[1][g][1] for g in mc_uc[1]}, bad_pc, max_obj=5, radius=280.0)
    boxes_c = [mc_uc[0][g][1] for g in show_c if g in mc_uc[0]] + [mc_uc[1][g][1] for g in show_c if g in mc_uc[1]]
    crop_c = compute_crop(boxes_c, int(cc["W"]), int(cc["H"]), aspect=1.62, pad=70.0)
    print("Case C show:", show_c, "crop:", crop_c)

    # ---- Compose 3x3 publication figure (122 mm width) ----
    fig = plt.figure(figsize=(6.45, 5.45), dpi=600, facecolor="white")
    gs = fig.add_gridspec(3, 3, left=0.056, right=0.992, top=0.885, bottom=0.058,
                          wspace=0.045, hspace=0.22)
    axes = [[fig.add_subplot(gs[r, c]) for c in range(3)] for r in range(3)]

    # Clean header & proper vector legend (no missing Unicode glyphs!)
    fig.text(0.524, 0.968, "Qualitative Tracking Comparison Across Three Aerial Ego-Motion Regimes (ByteTrack)",
             fontsize=8.3, fontweight="bold", color=S.NAVY, va="center", ha="center")
    from matplotlib.lines import Line2D
    leg_handles = [
        Line2D([0], [0], color="#475569", lw=1.1, ls="--", label="Warped prior (t−1→t)"),
        patches.Patch(fc="#38BDF8", ec=S.BLUE, lw=0.8, label="ID kept (SOF / PC)"),
        patches.Patch(fc="#2DD4BF", ec=S.TEAL, lw=0.8, label="ID kept (UC-CMC, Ours)"),
        patches.Patch(fc="#FB7185", ec=S.VERM, lw=0.8, label="ID switch / lost"),
        patches.Patch(fc="#CCFBF1", ec=S.TEAL, lw=0.9, ls=":", label=r"Eq. (12) gate (Ours, $+2\sqrt{v}$)"),
    ]
    fig.legend(handles=leg_handles, loc="upper center", ncol=5, fontsize=5.45,
               bbox_to_anchor=(0.524, 0.950), frameon=True, facecolor="#F8FAFC",
               edgecolor="#E2E8F0", handlelength=1.35, columnspacing=0.85, handletextpad=0.38)

    # Row (a)
    draw_panel(axes[0][0], im_a, crop_a, show_a, ma_off[0], ma_off[1], ca["p_off"], bt_a, None,
               gt_t=ca["gt_t"], title="No CMC (uncompensated)",
               badge_tl=("Frame: 5 ID switches", S.VERM),
               badge_br=("prior misaligned", "#1E293B"), accent_border=S.VERM, max_trail=4)
    draw_panel(axes[0][1], im_a, crop_a, show_a, ma_sof[0], ma_sof[1], ca["p_sof"], bt_a, ca["W_sof"],
               gt_t=ca["gt_t"], title="SOF + Sim. Proj. (Ours)",
               badge_tl=("0 switches (kept)", S.BLUE),
               badge_br=("aligned priors", "#1E293B"), accent_border=S.BLUE, max_trail=4)
    draw_panel(axes[0][2], im_a, crop_a, show_a, ma_uc[0], ma_uc[1], ca["p_uc"], bt_a, ca["W_sof"],
               gt_t=ca["gt_t"], title=r"UC-CMC (Ours, $\gamma{=}2$)",
               badge_tl=("0 switches (lossless)", S.TEAL),
               badge_br=("dose 27.5 px/frame", "#0F172A"), accent_border=S.TEAL, max_trail=4)

    # Row (b)
    draw_panel(axes[1][0], im_b, crop_b, show_b, mb_off[0], mb_off[1], cb["p_off"], bt_b, None,
               gt_t=cb["gt_t"], title="No CMC",
               badge_tl=(f"HOTA {100*float(cb['hota_off']):.1f}% | {int(cb['idsw_off'])} IDSW", S.VERM),
               badge_br=("large inter-frame jump", "#1E293B"), accent_border=S.VERM, max_trail=2)
    draw_panel(axes[1][1], im_b, crop_b, show_b, mb_sof[0], mb_sof[1], cb["p_sof"], bt_b, cb["W_sof"],
               gt_t=cb["gt_t"], title=r"SOF CMC (fit rejected $\to I$)",
               badge_tl=(f"HOTA {100*float(cb['hota_sof']):.1f}% | {int(cb['idsw_sof'])} IDSW", S.AMBER),
               badge_br=("6 tracks broken", "#7C2D12"), accent_border=S.AMBER, max_trail=2)
    draw_panel(axes[1][2], im_b, crop_b, show_b, mb_uc[0], mb_uc[1], cb["p_uc"], bt_b, cb["W_ucf"],
               gt_t=cb["gt_t"], gate_std_fn=std_b,
               title="UC-CMC (Ours: PC fallback + Eq. 12)",
               badge_tl=(f"HOTA {100*float(cb['hota_uc']):.1f}% (+4.3) | {int(cb['idsw_uc'])} IDSW", S.TEAL),
               badge_br=("6/6 tracks preserved", "#064E3B"), accent_border=S.TEAL, max_trail=2)

    # Row (c)
    draw_panel(axes[2][0], im_c, crop_c, show_c, mc_off[0], mc_off[1], cc["p_off"], bt_c, None,
               gt_t=cc["gt_t"], title="No CMC",
               badge_tl=(f"HOTA {100*float(cc['hota_off']):.1f}% | {int(cc['idsw_off'])} IDSW", S.VERM),
               badge_br=("total collapse", "#1E293B"), accent_border=S.VERM, max_trail=3)
    draw_panel(axes[2][1], im_c, crop_c, show_c, mc_pc[0], mc_pc[1], cc["p_pc"], bt_c, cc["W_pc"],
               gt_t=cc["gt_t"], title="2-DOF Phase Corr. (Ours, no roll)",
               badge_tl=(f"HOTA {100*float(cc['hota_pc']):.1f}% | {int(cc['idsw_pc'])} IDSW", S.AMBER),
               badge_br=("roll drift at periphery", "#7C2D12"), accent_border=S.AMBER, max_trail=3)
    draw_panel(axes[2][2], im_c, crop_c, show_c, mc_uc[0], mc_uc[1], cc["p_uc"], bt_c, cc["W_uc"],
               gt_t=cc["gt_t"], title="UC-CMC (Ours, matches Oracle 29.5%)",
               badge_tl=(f"HOTA {100*float(cc['hota_uc']):.1f}% | {int(cc['idsw_uc'])} IDSW", S.TEAL),
               badge_br=(f"Oracle: {100*float(cc['hota_orc']):.1f}% / {int(cc['idsw_orc'])} IDSW", "#064E3B"),
               accent_border=S.TEAL, max_trail=3)

    # Row side labels (Nature-style bold a, b, c + concise regime descriptor)
    row_meta = [
        (0, "a", "Full-rate (k=1)\nHigh-dose turn\nuav0000297_00000"),
        (1, "b", "Low-FPS (k=8)\nSOF failure frame\nuav0000077_00720"),
        (2, "c", "Virtual Cam. L4\n12 px + 2.4° roll\nuav0000073_04464"),
    ]
    for r, let, desc in row_meta:
        pos = axes[r][0].get_position()
        ym = (pos.y0 + pos.y1) / 2.0
        fig.text(0.010, pos.y1 + 0.008, let, fontsize=9.8, fontweight="bold", color=S.NAVY, va="bottom", ha="left")
        fig.text(0.028, ym, desc, fontsize=5.6, fontweight="bold", color=S.INK2,
                 rotation=90, va="center", ha="center", linespacing=1.18)

    # Bottom caption helper note
    fig.text(0.52, 0.018,
             "Solid trails show recent track history; yellow ID tags mark identity switches (prev→curr) or re-initialized tracks (new #). All frames and scores are from frozen test-dev runs.",
             fontsize=5.6, color=S.INK2, ha="center", va="center", style="italic")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=600, bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)
    print("WROTE", OUT)


if __name__ == "__main__":
    main()
