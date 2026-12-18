#!/usr/bin/env python3
"""Regenerate Figs. 1a, 1b-c, 4, 5 in unified Nature/IJCV style (600 DPI).

Outputs:
  paper/figs/fig_qual.png      : Fig. 1a (real uav0000009_03358_v f138, 17 IDSW -> 0)
  paper/figs/fig_teaser.png    : Fig. 1b-c (relative-dose IDSW curve + benchmark share)
  paper/figs/fig_cmc_dose.png  : Fig. 4 (within-seq dose quintiles + per-seq Spearman)
  paper/figs/fig_noise.png     : Fig. 5 (rotation noise tolerance & collapse regimes)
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
import matplotlib.patheffects as pe
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator
import numpy as np

import ijcv_style as S

DATA = S.DATA
VIS = S.VIS
OUT = S.OUT
MM = S.MM
W_FULL = S.W_FULL


def load_json(name: str):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


# ==========================================================================
# 1. Fig. 1a: fig_qual.png (enhanced visual clarity, shift vector, badges)
# ==========================================================================
def make_fig_qual():
    meta = json.loads((VIS / "fig1a_meta.json").read_text(encoding="utf-8"))
    im = cv2.cvtColor(cv2.imread(str(VIS / "f2_curr.jpg")), cv2.COLOR_BGR2RGB)
    W3 = np.asarray(meta["W_sof"], float)
    show = meta["show"][:4]  # cleanest 4-car cluster as in original caption

    def warp_box(b, H):
        c = np.array([[b[0], b[1], 1], [b[2], b[1], 1], [b[0], b[3], 1], [b[2], b[3], 1]], float) @ H.T
        c = c[:, :2] / c[:, 2:3]
        return np.r_[c.min(0), c.max(0)]

    prior = {
        "off": {g: np.asarray(meta["off_prev"][str(g)][1], float) for g in show},
        "sof": {g: warp_box(np.asarray(meta["sof_prev"][str(g)][1], float), W3) for g in show},
    }
    curr = {
        "off": {g: (meta["off_prev"][str(g)][0], meta["off_curr"][str(g)][0], np.asarray(meta["off_curr"][str(g)][1], float)) for g in show},
        "sof": {g: (meta["sof_prev"][str(g)][0], meta["sof_curr"][str(g)][0], np.asarray(meta["sof_curr"][str(g)][1], float)) for g in show},
    }
    allb = np.array([b for arm in prior for b in prior[arm].values()] +
                    [curr[arm][g][2] for arm in curr for g in show])
    x1, y1 = allb[:, :2].min(0)
    x2, y2 = allb[:, 2:].max(0)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    half = max(x2 - x1, (y2 - y1) * 1.48) / 2.0 + 46
    X1, X2 = int(max(0, cx - half)), int(min(meta["W"], cx + half))
    hh = (X2 - X1) / 1.48 / 2.0
    Y1, Y2 = int(max(0, cy - hh)), int(min(meta["H"], cy + hh))

    fig, axes = plt.subplots(1, 2, figsize=(W_FULL, 44 * MM),
                             gridspec_kw={"wspace": 0.045})
    stroke = [pe.withStroke(linewidth=1.7, foreground="black")]
    specs = [
        ("off", "No CMC (uncompensated)", "17 IDSW in frame 138", S.VERM),
        ("sof", "SOF + Sim. Proj. (Ours)", "0 IDSW (all preserved)", S.BLUE),
    ]
    for ax, (arm, title, badge, bcol) in zip(axes, specs):
        ax.imshow(im[Y1:Y2, X1:X2])
        ax.set_xlim(0, X2 - X1)
        ax.set_ylim(Y2 - Y1, 0)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(bcol)
            sp.set_linewidth(0.95)
        for g in show:
            p = prior[arm][g]
            ax.add_patch(patches.Rectangle(
                (p[0] - X1, p[1] - Y1), p[2] - p[0], p[3] - p[1],
                fill=False, lw=0.95, ls=(0, (2.4, 1.4)), ec="white", zorder=5,
            ))
            pid0, pid1, b = curr[arm][g]
            kept = (pid0 == pid1)
            col = "#38BDF8" if kept else "#FB7185"
            ax.add_patch(patches.Rectangle(
                (b[0] - X1, b[1] - Y1), b[2] - b[0], b[3] - b[1],
                fill=False, lw=1.35, ec=col, zorder=7,
            ))
            # Draw shift connector arrow from prior center to current center on No-CMC panel
            if arm == "off":
                pcx, pcy = (p[0] + p[2]) / 2 - X1, (p[1] + p[3]) / 2 - Y1
                bcx, bcy = (b[0] + b[2]) / 2 - X1, (b[1] + b[3]) / 2 - Y1
                ax.annotate("", xy=(bcx, bcy), xytext=(pcx, pcy),
                            arrowprops=dict(arrowstyle="-|>", color="#FDE047", lw=0.85, mutation_scale=5.5),
                            zorder=6)
            lbl = f"#{pid1 % 1000000}" if kept else f"{pid0 % 1000000}→{pid1 % 1000000}"
            ax.text(b[0] - X1, b[3] - Y1 + 2.5, lbl,
                    color="white" if kept else "#FEF08A",
                    fontsize=5.6, fontweight="bold", ha="left", va="top",
                    path_effects=stroke, zorder=9)
        ax.set_title(title, fontsize=7.0, fontweight="bold", color=S.NAVY, pad=2.5)
        ax.text(0.03, 0.95, badge, transform=ax.transAxes, fontsize=5.6, fontweight="bold",
                color="white", ha="left", va="top", zorder=11,
                bbox=dict(boxstyle="round,pad=0.22", fc=bcol, ec="none", alpha=0.90))
        if arm == "off":
            ax.text(0.97, 0.05, "camera shift: 15.8 px", transform=ax.transAxes,
                    fontsize=5.4, fontweight="bold", color="#FDE047", ha="right", va="bottom",
                    zorder=11, bbox=dict(boxstyle="round,pad=0.2", fc="#0F172A", ec="none", alpha=0.82))
        else:
            ax.text(0.97, 0.05, "dashed: warped f137 prior", transform=ax.transAxes,
                    fontsize=5.3, fontweight="bold", color="white", ha="right", va="bottom",
                    zorder=11, bbox=dict(boxstyle="round,pad=0.2", fc="#0F172A", ec="none", alpha=0.82))

    fig.savefig(OUT / "fig_qual.png")
    plt.close(fig)
    print("WROTE", OUT / "fig_qual.png")


# ==========================================================================
# 2. Fig. 1b-c: fig_teaser.png (with high-dose shaded regime & clean callout)
# ==========================================================================
def make_fig_teaser():
    rel = load_json("rel_dose.json")
    vd = rel["sets"]["visdrone"]["bins"]["bytetrack"]
    ua = rel["sets"]["uavdt"]["bins"]["bytetrack"]
    gt_vd = np.array(vd["gt"], float)
    gt_ua = np.array(ua["gt"], float)
    x = np.arange(5)
    labels = ["<.05", ".05–.1", ".1–.25", ".25–.5", "≥.5"]

    fig, (a, b) = plt.subplots(1, 2, figsize=(W_FULL, 45 * MM),
                               gridspec_kw={"width_ratios": [1.28, 1.0], "wspace": 0.34})
    S.style_axis(a, "y")
    S.style_axis(b, "y")

    # Shaded severe-motion regime (relative dose >= 0.1)
    a.axvspan(1.5, 4.45, color=S.VERM, alpha=0.055, zorder=0)
    a.axvline(1.5, color=S.VERM, lw=0.65, ls=":", alpha=0.55, zorder=1)
    a.text(3.0, 128, r"High relative dose ($\tilde{d}_t \geq 0.1$)", fontsize=5.6,
           color=S.VERM, ha="center", va="top", fontweight="bold", alpha=0.9)

    series = [
        (vd["off"], S.VERM, "o", False, "-",  "VisDrone, no CMC"),
        (ua["off"], "#B42318", "D", False, "--", "UAVDT, no CMC"),
        (vd["sof"], S.BLUE, "o", True,  "-",  "VisDrone, CMC"),
        (ua["sof"], "#2563EB", "D", True,  "--", "UAVDT, CMC"),
    ]
    for y, c, m, filled, ls, lab in series:
        a.plot(x, y, ls=ls, color=c, lw=1.45, marker=m, ms=4.2 if m == "o" else 3.7,
               mfc=c if filled else "white", mec=c, mew=1.15, zorder=3, label=lab)
    a.set_yscale("log")
    a.set_ylim(0.22, 165)
    a.set_xlim(-0.35, 6.25)
    a.set_xticks(x)
    a.set_xticklabels(labels, fontsize=6.1)
    a.set_xlabel(r"Relative dose $\tilde{d}_t$ (camera shift / object size)")
    a.set_ylabel("ID switches / 1,000 GT boxes")
    # Direct right-end labels with clean vertical spacing
    ends = [
        ("UAVDT, no CMC",    ua["off"][-1], 1.18, "#B42318"),
        ("VisDrone, no CMC", vd["off"][-1], 0.85, S.VERM),
        ("UAVDT, CMC",       ua["sof"][-1], 1.32, "#2563EB"),
        ("VisDrone, CMC",    vd["sof"][-1], 0.72, S.BLUE),
    ]
    for lab, yv, fac, col in ends:
        a.annotate(lab, (4, yv), xytext=(4.16, yv * fac), fontsize=5.5, fontweight="bold",
                   color=col, va="center", ha="left", annotation_clip=False)
    S.panel_letter(a, "b", dx=-0.16, dy=1.03)

    # Panel (c): grouped bars with shaded >=0.1 zone
    b.axvspan(1.5, 4.5, color=S.VERM, alpha=0.055, zorder=0)
    b.axvline(1.5, color=S.VERM, lw=0.65, ls=":", alpha=0.55, zorder=1)
    w = 0.37
    sv = 100.0 * gt_vd / gt_vd.sum()
    su = 100.0 * gt_ua / gt_ua.sum()
    b.bar(x - w / 2 - 0.01, sv, w, color=S.NAVY, edgecolor="white", lw=0.4,
          label="VisDrone test-dev", zorder=3)
    b.bar(x + w / 2 + 0.01, su, w, color="#94A3B8", hatch="////", edgecolor="white", lw=0.4,
          label="UAVDT test", zorder=3)
    for i in range(2, 5):
        b.text(x[i] - w / 2 - 0.01, sv[i] + 1.8, f"{sv[i]:.1f}", fontsize=5.2,
               ha="center", color=S.NAVY, fontweight="bold")
        b.text(x[i] + w / 2 + 0.01, su[i] + 1.8, f"{su[i]:.1f}", fontsize=5.2,
               ha="center", color=S.INK2)
    hv = 100.0 * gt_vd[2:].sum() / gt_vd.sum()
    hu = 100.0 * gt_ua[2:].sum() / gt_ua.sum()
    b.text(3.0, 52, f"Boxes with $\\tilde{{d}}_t \\geq 0.1$:\nVisDrone: {hv:.1f}%\nUAVDT: {hu:.1f}% ({hv/hu:.0f}$\\times$ rarer)",
           fontsize=5.6, ha="center", va="center", color=S.NAVY, fontweight="bold",
           linespacing=1.28, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=S.BORDER, lw=0.6, alpha=0.94))
    b.set_xticks(x)
    b.set_xticklabels(labels, fontsize=6.1)
    b.set_xlabel(r"Relative dose $\tilde{d}_t$")
    b.set_ylabel("Share of GT boxes (%)")
    b.set_ylim(0, 94)
    b.legend(loc="upper right", fontsize=5.6, borderaxespad=0.25)
    S.panel_letter(b, "c", dx=-0.19, dy=1.03)

    fig.savefig(OUT / "fig_teaser.png")
    plt.close(fig)
    print("WROTE", OUT / "fig_teaser.png")


# ==========================================================================
# 3. Fig. 4: fig_cmc_dose.png (within-seq quintiles + per-seq Spearman)
# ==========================================================================
def make_fig_cmc_dose():
    an = load_json("an_td_v11l_bytetrack_cmc.json")
    ds = load_json("td_dose_stats.json")
    arm = an["arms"]["bytetrack__sof"]
    q = np.array(ds["quintile_mean"])
    ref = np.array(arm["idsw_speed"]["idsw_ref"])
    cmc = np.array(arm["idsw_speed"]["idsw_arm"])

    fig, (a, b) = plt.subplots(1, 2, figsize=(W_FULL, 47 * MM),
                               gridspec_kw={"wspace": 0.36})
    S.style_axis(a, "y")
    S.style_axis(b, "y")

    # Shaded gap between No CMC and CMC + highlight Q5
    a.fill_between(q, cmc, ref, color=S.VERM, alpha=0.10, zorder=2)
    a.axvspan(q[-1] * 0.72, q[-1] * 1.45, color=S.BLUE_BG, alpha=0.65, zorder=0)
    a.plot(q, ref, color=S.VERM, lw=1.6, marker="o", ms=4.3,
           mfc="white", mec=S.VERM, mew=1.2, zorder=4)
    a.plot(q, cmc, color=S.BLUE, lw=1.6, marker="s", ms=4.2,
           mfc=S.BLUE, mec="white", mew=0.5, zorder=4)
    a.set_xscale("log")
    a.set_xticks(q)
    a.set_xticklabels([f"{x:.1f}" if x < 9.5 else f"{x:.0f}" for x in q])
    a.minorticks_off()
    a.set_xlabel("Ego-motion dose (px/frame),\nwithin-sequence quintile mean")
    a.set_ylabel("ID switches / 1,000 GT boxes")
    a.set_ylim(0, max(ref) * 1.18)
    a.set_xlim(q[0] / 1.30, q[-1] * 2.15)
    a.text(q[-2] * 0.92, ref[-2] + 1.15, "No CMC", color=S.VERM, ha="right",
           va="bottom", fontsize=6.4, fontweight="bold")
    a.text(q[-2] * 1.12, cmc[-2] - 0.52, "SOF + Sim. (Ours)", color=S.BLUE, ha="left",
           va="center", fontsize=6.1, fontweight="bold")
    # Reduction bracket at Q5
    xb = q[-1] * 1.24
    a.annotate("", xy=(xb, cmc[-1]), xytext=(xb, ref[-1]),
               arrowprops=dict(arrowstyle="<->", color=S.NAVY, lw=0.85, shrinkA=1, shrinkB=1, mutation_scale=6))
    a.text(xb * 1.08, (ref[-1] + cmc[-1]) / 2.0,
           f"$-${100 * (1 - cmc[-1] / ref[-1]):.0f}%\nin Q5", ha="left",
           va="center", fontsize=6.2, color=S.NAVY, fontweight="bold", linespacing=1.1)
    S.panel_letter(a, "a", dx=-0.18, dy=1.04)

    # Panel (b): Per-sequence HOTA gain vs median dose
    sets = [("VisDrone (n=17)", arm, ds, S.BLUE, "o")]
    if (DATA / "an_ua_v11l_bytetrack_cmc.json").exists():
        sets.append((
            "UAVDT (n=20)",
            load_json("an_ua_v11l_bytetrack_cmc.json")["arms"]["bytetrack__sof"],
            load_json("ua_dose_stats.json"),
            "#475569", "D",
        ))
    b.axhline(0, color=S.NAVY, lw=0.75, zorder=1)
    xs, ys, notes = [], [], []
    for lab, arm_b, ds_b, col, mk in sets:
        gains = arm_b["seq_level"]["gains"]["HOTA"]
        names = sorted(gains)
        x = np.array([ds_b["per_seq"][n]["median"] for n in names])
        y = np.array([100.0 * gains[n] for n in names])
        b.scatter(x, y, s=22 if mk == "o" else 18, color=col, marker=mk,
                  edgecolor="white", linewidth=0.55, alpha=0.92, zorder=3, label=lab)
        sl = arm_b["seq_level"]["HOTA~median"]
        pstr = "<0.01" if sl["p"] < 0.01 else f"={sl['p']:.2f}"
        short = lab.split()[0]
        notes.append(f"{short}: $\\rho={sl['rho']:.2f}$ ($p${pstr})")
        xs.append(x)
        ys.append(y)
    x_all, y_all = np.concatenate(xs), np.concatenate(ys)
    b.set_xscale("log")
    b.set_xlabel("Sequence median dose (px/frame)")
    b.set_ylabel(r"$\Delta$HOTA with CMC (pts)")
    b.text(0.035, 0.96, "Spearman rank corr.\n" + "\n".join(notes), transform=b.transAxes,
           ha="left", va="top", fontsize=5.7, color=S.NAVY, linespacing=1.28,
           bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec=S.BORDER, lw=0.55, alpha=0.92))
    b.legend(loc="upper left", bbox_to_anchor=(0.01, 0.68),
             handletextpad=0.25, borderaxespad=0.2, fontsize=5.8)
    ticks = [t for t in (0.125, 0.25, 0.5, 1, 2, 4, 8) if x_all.min() / 1.3 <= t <= x_all.max() * 1.3]
    b.xaxis.set_major_locator(FixedLocator(ticks))
    b.set_xticklabels([f"{t:g}" for t in ticks])
    b.xaxis.set_minor_locator(NullLocator())
    b.xaxis.set_minor_formatter(NullFormatter())
    b.set_ylim(min(-1.2, y_all.min() - 1.0), y_all.max() * 1.24)
    S.panel_letter(b, "b", dx=-0.16, dy=1.04)

    fig.savefig(OUT / "fig_cmc_dose.png")
    plt.close(fig)
    print("WROTE", OUT / "fig_cmc_dose.png")


# ==========================================================================
# 4. Fig. 5: fig_noise.png (shaded tolerance/collapse regimes, clean labels)
# ==========================================================================
def make_fig_noise():
    fig, ax = plt.subplots(figsize=(94 * MM, 52 * MM))
    S.style_axis(ax, "y")
    sig = ["0.05", "0.1", "0.25", "0.5", "1", "2", "4"]
    s = np.array([float(v) for v in sig])

    # Shaded physical regimes: sub-degree tolerance vs collapse
    ax.axvspan(0.04, 0.25, color=S.TEAL, alpha=0.075, zorder=0)
    ax.axvspan(1.0, 4.35, color="#64748B", alpha=0.085, zorder=0)
    ax.axvline(0.25, color=S.TEAL, lw=0.65, ls=":", alpha=0.65, zorder=1)
    ax.axvline(1.0, color="#475569", lw=0.65, ls=":", alpha=0.65, zorder=1)
    ax.text(0.10, 52.1, "Sub-degree\ntolerance", fontsize=5.7, color="#0A664F",
            ha="center", va="top", fontweight="bold", linespacing=1.12)
    ax.text(2.05, 52.1, "Collapse regime\n(worse than no CMC)", fontsize=5.7, color=S.NAVY,
            ha="center", va="top", fontweight="bold", linespacing=1.12)

    trackers = [("bytetrack", "ByteTrack", S.TRACKER_COL["bytetrack"], S.TRACKER_MARK["bytetrack"]),
                ("ocsort", "OC-SORT", S.TRACKER_COL["ocsort"], S.TRACKER_MARK["ocsort"])]
    right_labels = []
    for key, label, col, mk in trackers:
        an = load_json(f"an_td_v11l_{key}_noise.json")["arms"]
        h = np.array([100.0 * an[f"{key}__sof_n{v}"]["det"]["HOTA"] for v in sig])
        h0 = 100.0 * an[f"{key}__sof"]["det"]["HOTA"]
        hoff = 100.0 * an[f"{key}__off"]["det"]["HOTA"]
        ax.plot(s, h, color=col, lw=1.6, marker=mk, ms=4.2,
                markeredgecolor="white", markeredgewidth=0.55, zorder=4, label=f"{label} (noisy CMC)")
        ax.axhline(h0, color=col, lw=0.85, ls=":", alpha=0.85, zorder=2)
        ax.axhline(hoff, color=col, lw=0.85, ls="--", alpha=0.85, zorder=2)
        right_labels.append((h0, f"{label}, clean CMC", col))
        right_labels.append((hoff, f"{label}, no CMC", col))

    # Automatic collision-free vertical placement for right-edge reference labels
    right_labels.sort(key=lambda t: t[0], reverse=True)
    placed_y = []
    for y_val, txt, col in right_labels:
        y_draw = y_val
        for py in placed_y:
            if abs(y_draw - py) < 1.55:
                y_draw = py - 1.65
        placed_y.append(y_draw)
        ax.annotate(
            txt, xy=(4.25, y_val), xytext=(4.65, y_draw),
            fontsize=5.8, fontweight="bold", color=col, ha="left", va="center",
            annotation_clip=False,
            arrowprops=dict(arrowstyle="-", color=col, lw=0.5, alpha=0.65) if abs(y_draw - y_val) > 0.2 else None,
        )

    ax.set_xscale("log")
    ax.set_xticks(s)
    ax.set_xticklabels(sig)
    ax.minorticks_off()
    ax.set_xlabel(r"Rotation noise added to the warp, $\sigma$ (deg/frame)")
    ax.set_ylabel("HOTA (%)")
    ax.set_xlim(0.04, 4.35)
    ax.set_ylim(21.0, 53.0)
    ax.legend(loc="lower left", fontsize=5.8, borderaxespad=0.35)
    fig.savefig(OUT / "fig_noise.png")
    plt.close(fig)
    print("WROTE", OUT / "fig_noise.png")


if __name__ == "__main__":
    make_fig_qual()
    make_fig_teaser()
    make_fig_cmc_dose()
    make_fig_noise()
