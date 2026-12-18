#!/usr/bin/env python3
"""Regenerate Figs. 3, 6, 7 and new Validation-Calibrated SOTA figure in Nature/IJCV style.

Pure NumPy (no scipy required — exact DP Wilcoxon signed-rank p-value included).

Outputs:
  paper/figs/fig_sota.png          : Panoramic 9-tracker VisDrone + 6-tracker UAVDT
  paper/figs/fig_valcal_sota.png   : Zero-leakage validation-calibrated 9-tracker SOTA
  paper/figs/fig_uccmc.png         : 9-tracker low-FPS scalability + lever-arm vs const gate
  paper/figs/fig_canvas_oracle.png : Virtual-camera causal injection & Oracle CMC ceiling
"""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import ijcv_style as S

DATA = S.DATA
UC_DIR = DATA / "uccmc_td"
OUT = S.OUT
MM = S.MM
W_FULL = S.W_FULL

CORE_ORDER = ["bytetrack", "ocsort", "botsort", "deepocsort", "hybridsort", "boosttrack"]
EXT_ORDER = ["strongsort", "occluboost", "tracktrack"]
ALL9 = CORE_ORDER + EXT_ORDER


def load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def exact_wilcoxon_p(diffs: np.ndarray) -> float:
    """Exact two-sided Wilcoxon signed-rank test p-value (pure Python DP, no ties assumed)."""
    d = np.asarray(diffs, float)
    d = d[np.abs(d) > 1e-12]
    n = len(d)
    if n < 2:
        return 1.0
    ranks = np.argsort(np.argsort(np.abs(d))) + 1
    w_pos = int(round(ranks[d > 0].sum()))
    total = n * (n + 1) // 2
    w = min(w_pos, total - w_pos)
    # DP count of subsets of {1..n} summing to s
    dp = [0] * (total + 1)
    dp[0] = 1
    for r in range(1, n + 1):
        for s in range(total, r - 1, -1):
            dp[s] += dp[s - r]
    tail = sum(dp[:w + 1])
    return min(1.0, 2.0 * tail / (2 ** n))


def seq_stats(a_ps: dict, b_ps: dict):
    seqs = sorted(a_ps)
    g = np.array([100.0 * (a_ps[s]["HOTA"] - b_ps[s]["HOTA"]) for s in seqs])
    pv = exact_wilcoxon_p(g)
    rng = np.random.default_rng(42)
    boot = rng.choice(g, size=(10000, len(g)), replace=True).mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return g, float(g.mean()), (float(lo), float(hi)), int((g > 1e-9).sum()), len(g), pv


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running = max(running, val)
        adj[idx] = running
    return adj.tolist()


# ==========================================================================
# 1. Fig. 3: fig_sota.png (Panoramic DetA-AssA + Per-Sequence dHOTA CIs)
# ==========================================================================
def make_fig_sota():
    sota = load_json(DATA / "sota.json")
    ext = load_json(DATA / "ext_sota_report.json")

    fig = plt.figure(figsize=(160 * MM, 130 * MM))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.94], hspace=0.62,
                          wspace=0.18, left=0.125, right=0.985, top=0.955, bottom=0.065)
    axa, axb = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    axc, axd = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    for ax in (axa, axb):
        S.style_axis(ax, None)
        ax.grid(True, linestyle="-", lw=0.4, color="#CBD5E1", alpha=0.5, zorder=0)
    for ax in (axc, axd):
        S.style_axis(ax, "x")

    # (a) VisDrone DetA vs AssA
    sx, sy = 20.0, 20.0
    x0, y0 = 21.5, 46.0
    gx = np.linspace(x0, x0 + sx, 400)
    for h in range(30, 65, 5):
        gy = h * h / gx
        m = (gy >= y0) & (gy <= y0 + sy)
        if m.sum() >= 2:
            axa.plot(gx[m], gy[m], ls=":", lw=0.65, color="#94A3B8", zorder=1)
            i = np.where(m)[0][0]
            if gy[i] > y0 + sy - 0.8:
                axa.text(gx[i] + 0.25, y0 + sy - 0.35, ("HOTA " if h == 40 else "") + f"{h}",
                         fontsize=5.3, color=S.INK2, ha="left", va="top")
    for tr in ALL9:
        if tr in CORE_ORDER:
            a, b = sota["vd"]["trackers"][tr]["none"], sota["vd"]["trackers"][tr]["cmc"]
        else:
            a, b = ext[tr]["off"]["det"], ext[tr]["sof"]["det"]
        xa, ya, xb, yb = 100 * a["DetA"], 100 * a["AssA"], 100 * b["DetA"], 100 * b["AssA"]
        c, mk = S.TRACKER_COL[tr], S.TRACKER_MARK[tr]
        axa.annotate("", xy=(xb, yb), xytext=(xa, ya),
                     arrowprops=dict(arrowstyle="-|>", lw=1.05, color=c,
                                     shrinkA=2.8, shrinkB=2.8, mutation_scale=5.8), zorder=3)
        axa.plot(xa, ya, mk, ms=4.0, mfc="white", mec=c, mew=1.0, zorder=4)
        axa.plot(xb, yb, mk, ms=4.3, color=c, mec="white", mew=0.45, zorder=5, label=S.TRACKER_NAME[tr])
    sfs = sota["vd"]["trackers"]["sfsort"]["none"]
    axa.plot(100 * sfs["DetA"], 100 * sfs["AssA"], "x", ms=4.4, color=S.INK2, mew=1.1,
             zorder=4, label="SFSORT (no CMC)")
    axa.set_xlim(x0, x0 + sx)
    axa.set_ylim(y0, y0 + sy)
    axa.set_aspect("equal")
    axa.set_xlabel("DetA (%)")
    axa.set_ylabel("AssA (%)")
    axa.set_title("VisDrone2019-MOT test-dev (9 trackers)", fontsize=7.0, color=S.NAVY, pad=3)

    # (b) UAVDT DetA vs AssA
    x0u, y0u = 28.0, 48.0
    gxu = np.linspace(x0u, x0u + sx, 400)
    for h in range(35, 65, 5):
        gy = h * h / gxu
        m = (gy >= y0u) & (gy <= y0u + sy)
        if m.sum() >= 2:
            axb.plot(gxu[m], gy[m], ls=":", lw=0.65, color="#94A3B8", zorder=1)
            i = np.where(m)[0][0]
            if gy[i] > y0u + sy - 0.8:
                axb.text(gxu[i] + 0.25, y0u + sy - 0.35, ("HOTA " if h == 45 else "") + f"{h}",
                         fontsize=5.3, color=S.INK2, ha="left", va="top")
    for tr in CORE_ORDER:
        a, b = sota["ua"]["trackers"][tr]["none"], sota["ua"]["trackers"][tr]["cmc"]
        xa, ya, xb, yb = 100 * a["DetA"], 100 * a["AssA"], 100 * b["DetA"], 100 * b["AssA"]
        c, mk = S.TRACKER_COL[tr], S.TRACKER_MARK[tr]
        axb.annotate("", xy=(xb, yb), xytext=(xa, ya),
                     arrowprops=dict(arrowstyle="-|>", lw=1.05, color=c,
                                     shrinkA=2.5, shrinkB=2.5, mutation_scale=5.5), zorder=3)
        axb.plot(xa, ya, mk, ms=4.0, mfc="white", mec=c, mew=1.0, zorder=4)
        axb.plot(xb, yb, mk, ms=4.3, color=c, mec="white", mew=0.45, zorder=5)
    sfs_u = sota["ua"]["trackers"]["sfsort"]["none"]
    axb.plot(100 * sfs_u["DetA"], 100 * sfs_u["AssA"], "x", ms=4.4, color=S.INK2, mew=1.1, zorder=4)
    axb.set_xlim(x0u, x0u + sx)
    axb.set_ylim(y0u, y0u + sy)
    axb.set_aspect("equal")
    axb.set_xlabel("DetA (%)")
    axb.set_title("UAVDT-M test (6 core trackers)", fontsize=7.0, color=S.NAVY, pad=3)

    h, lab = axa.get_legend_handles_labels()
    leg = fig.legend(h, lab, loc="upper center", ncol=5, fontsize=5.7,
                     bbox_to_anchor=(0.555, 0.532), handletextpad=0.30, columnspacing=0.95,
                     frameon=True, facecolor="#F8FAFC", edgecolor=S.BORDER,
                     title="Open marker: No CMC (baseline)   |   Filled marker: + SOF Exact-Sim. Proj. (Eq. 11, Ours)",
                     title_fontsize=5.75)
    leg.get_frame().set_linewidth(0.55)

    # (c) VisDrone per-sequence dHOTA
    vd_stats, raw_ps = [], []
    for tr in ALL9:
        if tr in CORE_ORDER:
            t = sota["vd"]["trackers"][tr]
            v = np.array(t["dHOTA_seq"])
            m_val = t["mean_dHOTA_seq"]
            lo, hi = t["ci95_mean_dHOTA_seq"]
            npos, ntot, pv = t["n_pos"], t["n"], t["p_wilcoxon"]
        else:
            v, m_val, (lo, hi), npos, ntot, pv = seq_stats(ext[tr]["sof"]["per_seq"], ext[tr]["off"]["per_seq"])
        vd_stats.append((tr, v, m_val, lo, hi, npos, ntot))
        raw_ps.append(pv)
    adj_ps = holm_adjust(raw_ps)
    rng = np.random.default_rng(1)
    for i, ((tr, v, m_val, lo, hi, npos, ntot), ph) in enumerate(zip(vd_stats, adj_ps)):
        y = len(ALL9) - 1 - i
        if i % 2 == 1:
            axc.axhspan(y - 0.45, y + 0.45, color="#F8FAFC", zorder=0)
        axc.scatter(v, y - 0.13 + rng.uniform(-0.13, 0.13, len(v)), s=5.0,
                    color="#64748B", alpha=0.48, lw=0, zorder=2)
        c, mk = S.TRACKER_COL[tr], S.TRACKER_MARK[tr]
        axc.plot([lo, hi], [y + 0.20, y + 0.20], color=c, lw=1.7, solid_capstyle="round", zorder=3)
        axc.plot(m_val, y + 0.20, mk, ms=3.8, color=c, mec="white", mew=0.45, zorder=4)
        p_txt = "$p<$0.001" if ph < 0.001 else f"$p$={ph:.3f}"
        axc.text(17.9, y + 0.14, f"{npos}/{ntot}, {p_txt}", fontsize=5.0, color=S.NAVY,
                 fontweight="bold", ha="right", va="center")
    axc.axvline(0, color=S.NAVY, lw=0.75, zorder=1)
    axc.set_yticks(range(len(ALL9)))
    axc.set_yticklabels([S.TRACKER_NAME[t] for t in ALL9[::-1]], fontsize=6.1)
    axc.set_ylim(-0.55, len(ALL9) - 0.30)
    axc.set_xlim(-3.2, 18.4)
    axc.set_xlabel(r"Per-sequence $\Delta$HOTA (pts)")
    axc.set_title("VisDrone2019-MOT (Holm-adj. over 9)", fontsize=6.8, color=S.NAVY, pad=3)

    # (d) UAVDT per-sequence dHOTA
    for i, tr in enumerate(CORE_ORDER):
        t = sota["ua"]["trackers"][tr]
        y = len(ALL9) - 1 - i
        if i % 2 == 1:
            axd.axhspan(y - 0.45, y + 0.45, color="#F8FAFC", zorder=0)
        v = np.array(t["dHOTA_seq"])
        lo, hi = t["ci95_mean_dHOTA_seq"]
        m_val = t["mean_dHOTA_seq"]
        c, mk = S.TRACKER_COL[tr], S.TRACKER_MARK[tr]
        axd.scatter(v, y - 0.13 + rng.uniform(-0.13, 0.13, len(v)), s=5.0,
                    color="#64748B", alpha=0.48, lw=0, zorder=2)
        axd.plot([lo, hi], [y + 0.20, y + 0.20], color=c, lw=1.7, solid_capstyle="round", zorder=3)
        axd.plot(m_val, y + 0.20, mk, ms=3.8, color=c, mec="white", mew=0.45, zorder=4)
        ph = t["p_holm"]
        p_txt = f"$p$={ph:.2f}" if ph >= 0.01 else f"$p$={ph:.3f}"
        axd.text(17.9, y + 0.14, f"{t['n_pos']}/{t['n']}, {p_txt}", fontsize=5.0, color=S.INK2,
                 ha="right", va="center")
    axd.axvline(0, color=S.NAVY, lw=0.75, zorder=1)
    axd.set_yticks(range(len(ALL9)))
    axd.set_yticklabels([""] * len(ALL9))
    axd.set_ylim(-0.55, len(ALL9) - 0.30)
    axd.set_xlim(-3.2, 18.4)
    axd.set_xlabel(r"Per-sequence $\Delta$HOTA (pts)")
    axd.set_title("UAVDT-M test (Holm-adj. over 6)", fontsize=6.8, color=S.NAVY, pad=3)
    axd.text(7.8, 1.15, "TOST equiv. to zero ($\\pm$0.5 pts):\n4 of 6 core trackers\n(high rel.-dose frames 9$\\times$ rarer)",
             fontsize=5.6, color=S.NAVY, ha="center", va="center", linespacing=1.28,
             bbox=dict(boxstyle="round,pad=0.35", fc=S.BG_SOFT, ec=S.BORDER, lw=0.6))

    for ax, s, dx in ((axa, "a", -0.18), (axb, "b", -0.11), (axc, "c", -0.18), (axd, "d", -0.11)):
        S.panel_letter(ax, s, dx=dx, dy=1.04)
    fig.savefig(OUT / "fig_sota.png")
    plt.close(fig)
    print("WROTE", OUT / "fig_sota.png")


# ==========================================================================
# 2. NEW Fig. (val-calibrated SOTA): fig_valcal_sota.png
# ==========================================================================
def make_fig_valcal_sota():
    vc = load_json(DATA / "val_calibrated_sota_report.json")["trackers"]
    items = [
        ("tracktrack",      "TrackTrack+R"),
        ("botsort_reid",    "BoT-SORT+R"),
        ("bytetrack",       "ByteTrack"),
        ("strongsort",      "StrongSORT+R"),
        ("deepocsort_reid", "Deep OC-SORT+R"),
        ("ocsort",          "OC-SORT"),
        ("hybridsort_reid", "Hybrid-SORT+R†"),
        ("boosttrack_reid", "BoostTrack+R"),
        ("occluboost",      "OccluBoost+R"),
    ]
    y = np.arange(len(items))[::-1]
    h_off = np.array([100.0 * vc[k]["strides"]["k1"]["off"]["HOTA"] for k, _ in items])
    h_uc  = np.array([100.0 * vc[k]["strides"]["k1"][vc[k]["uc_mode"]]["HOTA"] for k, _ in items])
    d_k8  = np.array([vc[k]["strides"]["k8"]["uc_vs_sof"]["dHOTA_seq_mean"] for k, _ in items])
    p_k8  = np.array([vc[k]["strides"]["k8"]["uc_vs_sof"]["p"] for k, _ in items])
    names = [nm for _, nm in items]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_FULL, 62 * MM),
                                   gridspec_kw={"width_ratios": [1.45, 1.0], "wspace": 0.14})
    S.style_axis(ax1, "x")
    S.style_axis(ax2, "x")

    # Panel (a): Dumbbell chart Off -> UC-CMC HOTA at k=1
    for i in range(len(items)):
        yi = y[i]
        if i % 2 == 1:
            ax1.axhspan(yi - 0.45, yi + 0.45, color="#F8FAFC", zorder=0)
        ax1.plot([h_off[i], h_uc[i]], [yi, yi], color=S.BLUE, lw=2.0, alpha=0.82, zorder=2)
        ax1.scatter([h_off[i]], [yi], s=26, facecolors="white", edgecolors=S.VERM, lw=1.2, zorder=4,
                    label="No CMC (baseline)" if i == 0 else None)
        ax1.scatter([h_uc[i]], [yi], s=32, color=S.TEAL, edgecolors="white", lw=0.5, zorder=5,
                    label="+ UC-CMC (Ours, frozen)" if i == 0 else None)
        ax1.text(h_uc[i] + 0.35, yi, f"{h_uc[i]:.1f}", fontsize=5.6, fontweight="bold",
                 color=S.NAVY, va="center", ha="left")
        ax1.text(h_off[i] - 0.35, yi, f"{h_off[i]:.1f}", fontsize=5.2,
                 color=S.INK2, va="center", ha="right")
    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=6.1)
    ax1.set_xlim(38.0, 54.6)
    ax1.set_ylim(-0.6, len(items) - 0.35)
    ax1.set_xlabel("Frozen test-dev HOTA (%, k=1)")
    ax1.set_title("Val-calibrated full-rate tracking", fontsize=6.9, color=S.NAVY, pad=3)
    ax1.legend(loc="lower right", fontsize=5.5, borderaxespad=0.28, frameon=True,
               facecolor="white", edgecolor=S.BORDER, handletextpad=0.3)
    S.panel_letter(ax1, "a", dx=-0.24, dy=1.04)

    # Panel (b): Horizontal bar chart of UC-CMC - SOF gain at k=8
    cols_b = [S.PINK if "Hybrid" in nm else S.TEAL for nm in names]
    ax2.barh(y, d_k8, height=0.56, color=cols_b, alpha=0.88, edgecolor="white", lw=0.4, zorder=3)
    for i in range(len(items)):
        yi = y[i]
        if i % 2 == 1:
            ax2.axhspan(yi - 0.45, yi + 0.45, color="#F8FAFC", zorder=0)
        star = "*" if p_k8[i] < 0.05 else ""
        ax2.text(d_k8[i] + 0.04, yi, f"+{d_k8[i]:.2f}{star}", fontsize=5.4, fontweight="bold",
                 color=S.NAVY, va="center", ha="left")
    ax2.axvline(0, color=S.NAVY, lw=0.7, zorder=2)
    ax2.set_yticks(y)
    ax2.set_yticklabels([""] * len(items))
    ax2.set_xlim(0.0, 2.30)
    ax2.set_ylim(-0.6, len(items) - 0.35)
    ax2.set_xlabel(r"Mean seq. $\Delta$HOTA (pts, k=8)")
    ax2.set_title("UC-CMC (Ours) vs. SOF (k=8)", fontsize=6.7, color=S.NAVY, pad=3)
    ax2.text(2.24, 2.0, "9/9 significant\n(*p ≤ 0.035;\nIoU: p ≤ 0.0013)", fontsize=4.9, color="#0A664F",
             fontweight="bold", ha="right", va="center", linespacing=1.18,
             bbox=dict(boxstyle="round,pad=0.22", fc=S.TEAL_BG, ec=S.TEAL, lw=0.5))
    S.panel_letter(ax2, "b", dx=-0.12, dy=1.04)

    fig.savefig(OUT / "fig_valcal_sota.png")
    plt.close(fig)
    print("WROTE", OUT / "fig_valcal_sota.png")


# ==========================================================================
# 3. Fig. 6: fig_uccmc.png (9-tracker subsampling + noise vs constant gate)
# ==========================================================================
def make_fig_uccmc():
    fr = load_json(UC_DIR / "uccmc_report_fullrate.json")
    s2 = load_json(UC_DIR / "uccmc_report_td_s2.json")
    s4 = load_json(UC_DIR / "uccmc_report_td_s4.json")
    s8 = load_json(UC_DIR / "uccmc_report_td_s8.json")
    nr = load_json(UC_DIR / "uccmc_report_noise.json")
    cg = {s: load_json(UC_DIR / f"uccmc_report_constgate_n{s}.json") for s in ("0.25", "0.5", "1", "2")}
    ext_reps = {
        1: load_json(DATA / "ext_sota_report.json"),
        2: load_json(DATA / "ext_sota_s2_report.json"),
        4: load_json(DATA / "ext_sota_s4_report.json"),
        8: load_json(DATA / "ext_sota_s8_report.json"),
    }
    core_reps = {1: fr, 2: s2, 4: s4, 8: s8}

    plot_seq_gains = {tr: [] for tr in ALL9}
    for tr in ALL9:
        for k in (1, 2, 4, 8):
            if tr in CORE_ORDER:
                dm = core_reps[k][tr]["uc_fcb_k2"]["dHOTA_mean"]
            else:
                arms = ext_reps[k][tr]
                _, dm, _, _, _, _ = seq_stats(arms["uc_fcb_k2"]["per_seq"], arms["sof"]["per_seq"])
            plot_seq_gains[tr].append(dm)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_FULL, 54 * MM),
                                   gridspec_kw={"wspace": 0.34})
    S.style_axis(ax1, "y")
    S.style_axis(ax2, "y")

    ks = [1, 2, 4, 8]
    ax1.axhspan(0.0, 1.95, color=S.TEAL, alpha=0.04, zorder=0)
    ax1.axhline(0.0, color=S.NAVY, lw=0.75, zorder=1)
    for tr in ALL9:
        ls = "--" if tr == "hybridsort" else ("-." if tr in EXT_ORDER else "-")
        lw = 1.15 if tr == "hybridsort" else 1.35
        ax1.plot(ks, plot_seq_gains[tr], color=S.TRACKER_COL[tr], ls=ls, lw=lw,
                 marker=S.TRACKER_MARK[tr], ms=3.8, markeredgecolor="white", markeredgewidth=0.45,
                 zorder=3, label=S.TRACKER_NAME[tr] + (" (DIoU)" if tr == "hybridsort" else ""))
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(ks)
    ax1.set_xticklabels(["1\n(1.2 px)", "2\n(2.5 px)", "4\n(4.0 px)", "8\n(7.9 px)"], fontsize=6.0)
    ax1.minorticks_off()
    ax1.set_xlabel("Subsampling stride $k$ (median seq. dose)")
    ax1.set_ylabel(r"Mean seq. $\Delta$HOTA: UC-CMC (Ours) $-$ SOF (pts)")
    ax1.set_ylim(-0.22, 1.92)
    ax1.set_xlim(0.84, 9.6)
    ax1.legend(loc="upper left", ncol=2, fontsize=4.8, handlelength=1.45,
               labelspacing=0.22, handletextpad=0.28, columnspacing=0.55,
               borderaxespad=0.18, frameon=True, facecolor="white", edgecolor="#E2E8F0")
    S.panel_letter(ax1, "a", dx=-0.18, dy=1.04)

    # Panel (b): Rotation noise vs matched constant gate with collision-free labels
    sigs_s = ["0.25", "0.5", "1", "2"]
    sigs = np.array([0.25, 0.5, 1.0, 2.0])
    end_labels = []
    for tr, mk in (("bytetrack", "o"), ("botsort", "^"), ("boosttrack", "P")):
        col = S.TRACKER_COL[tr]
        y_sn = [100.0 * nr[tr][f"sof_n{s}"]["HOTA"] for s in sigs_s]
        y_un = [100.0 * nr[tr][f"ucn{s}"]["HOTA"] for s in sigs_s]
        y_cg = []
        for s in sigs_s:
            uk = [k for k in cg[s][tr] if k.startswith("ucg")][0]
            y_cg.append(100.0 * cg[s][tr][uk]["HOTA"])
        ax2.fill_between(sigs, y_sn, y_un, color=col, alpha=0.07, zorder=1)
        ax2.plot(sigs, y_un, color=col, lw=1.55, ls="-", marker=mk, ms=4.0,
                 markeredgecolor="white", markeredgewidth=0.5, zorder=4)
        ax2.plot(sigs, y_cg, color=col, lw=1.05, ls="--", marker=mk, ms=3.3,
                 mfc="white", mec=col, mew=0.85, zorder=3)
        ax2.plot(sigs, y_sn, color=col, lw=0.95, ls=":", marker=mk, ms=2.9, alpha=0.8, zorder=2)
        end_labels.append((y_un[-1], S.TRACKER_NAME[tr], col))
    end_labels.sort(key=lambda t: t[0], reverse=True)
    placed = []
    for yv, nm, col in end_labels:
        yd = yv
        for py in placed:
            if abs(yd - py) < 1.9:
                yd = py - 2.0
        placed.append(yd)
        ax2.annotate(nm, xy=(2.05, yv), xytext=(2.22, yd), fontsize=5.7, fontweight="bold",
                     color=col, ha="left", va="center", annotation_clip=False,
                     arrowprops=dict(arrowstyle="-", color=col, lw=0.55, alpha=0.65) if abs(yd - yv) > 0.25 else None)
    ax2.plot([], [], color=S.NAVY, lw=1.5, ls="-", label="UC-CMC (Ours, Eq. 12)")
    ax2.plot([], [], color=S.NAVY, lw=1.05, ls="--", label="Matched const. gate")
    ax2.plot([], [], color=S.NAVY, lw=0.95, ls=":", label="SOF + noise")
    ax2.legend(loc="lower left", fontsize=5.4, handlelength=1.75, labelspacing=0.24,
               handletextpad=0.32, borderaxespad=0.22, frameon=True, facecolor="white", edgecolor="#E2E8F0")
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(sigs)
    ax2.set_xticklabels(["0.25", "0.5", "1", "2"])
    ax2.minorticks_off()
    ax2.set_xlabel(r"Added rotation noise $\sigma$ (deg/frame)")
    ax2.set_ylabel("HOTA (%)")
    ax2.set_xlim(0.21, 3.65)
    ax2.set_ylim(23.8, 49.0)
    S.panel_letter(ax2, "b", dx=-0.16, dy=1.04)

    fig.savefig(OUT / "fig_uccmc.png")
    plt.close(fig)
    print("WROTE", OUT / "fig_uccmc.png")


# ==========================================================================
# 4. Fig. 7: fig_canvas_oracle.png (top shared legend + Oracle ceiling callout)
# ==========================================================================
def make_fig_canvas_oracle():
    rep = load_json(DATA / "canvas_oracle_report.json")
    lvls = ["L0_base", "L1_mild", "L2_mod", "L3_high", "L4_extreme"]
    lvl_short = {"L0_base": "L0", "L1_mild": "L1", "L2_mod": "L2", "L3_high": "L3", "L4_extreme": "L4"}
    shifts = [rep["levels"][l]["diag_median"]["oracle_shift_med_px"] for l in lvls]
    x = np.arange(len(lvls))
    arm_style = [
        ("oracle", "Oracle CMC",          S.NAVY, "--", "*", 5.4),
        ("uc_fcb", "UC-CMC (Ours)",       S.TEAL, "-",  "^", 3.9),
        ("sof",    "SOF + sim. (Ours)",   S.BLUE, "-",  "s", 3.5),
        ("pc",     "Phase corr. (Ours)",  S.AMBER, "-.", "D", 3.3),
        ("off",    "No CMC (baseline)",   S.VERM, "-",  "o", 3.7),
    ]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(W_FULL, 52 * MM),
                                        gridspec_kw={"wspace": 0.42})
    fig.subplots_adjust(top=0.80, bottom=0.20)
    xtlabs = [f"{lvl_short[l]}\n{s:.1f}" for l, s in zip(lvls, shifts)]
    for ax, tr, title, pl in ((ax1, "bytetrack", "ByteTrack HOTA", "a"),
                              (ax2, "botsort", "BoT-SORT HOTA", "b")):
        S.style_axis(ax, "y")
        for arm, lab, col, ls, mk, ms in arm_style:
            ys = [100.0 * rep["levels"][l]["trackers"][tr][arm]["det"]["HOTA"] for l in lvls]
            ax.plot(x, ys, color=col, ls=ls, lw=1.4, marker=mk, ms=ms,
                    markeredgecolor="white" if arm != "oracle" else S.NAVY,
                    markeredgewidth=0.45, label=lab,
                    zorder=5 if arm == "oracle" else (4 if arm == "uc_fcb" else 3))
        ax.set_xticks(x)
        ax.set_xticklabels(xtlabs, fontsize=5.8)
        ax.set_xlabel("Level (med. shift, px)", fontsize=6.6)
        ax.set_ylim(2.0, 49.0)
        if pl == "a":
            ax.set_ylabel("HOTA (%)")
            ax.annotate("UC-CMC (Ours) within\n0.13 pts of Oracle", xy=(4, 40.7), xytext=(1.08, 11.5),
                        fontsize=5.0, fontweight="bold", color="#0A664F", ha="center",
                        bbox=dict(boxstyle="round,pad=0.20", fc=S.TEAL_BG, ec=S.TEAL, lw=0.5),
                        arrowprops=dict(arrowstyle="-|>", color=S.TEAL, lw=0.75, connectionstyle="arc3,rad=0.22"))
        ax.set_title(title, fontsize=6.9, color=S.NAVY, pad=3)
        S.panel_letter(ax, pl, dx=-0.20, dy=1.05)

    S.style_axis(ax3, "y")
    for arm, lab, col, ls, mk, ms in arm_style:
        ys_id = [rep["levels"][l]["trackers"]["bytetrack"][arm]["det"]["IDSW"] for l in lvls]
        ax3.plot(x, ys_id, color=col, ls=ls, lw=1.4, marker=mk, ms=ms,
                 markeredgecolor="white" if arm != "oracle" else S.NAVY,
                 markeredgewidth=0.45,
                 zorder=5 if arm == "oracle" else (4 if arm == "uc_fcb" else 3))
    ax3.set_yscale("log")
    ax3.set_xticks(x)
    ax3.set_xticklabels(xtlabs, fontsize=5.8)
    ax3.set_xlabel("Level (med. shift, px)", fontsize=6.6)
    ax3.set_ylabel("ID switches (log)", labelpad=1)
    ax3.set_ylim(14, 5800)
    ax3.set_title("ByteTrack IDSW", fontsize=6.9, color=S.NAVY, pad=3)
    S.panel_letter(ax3, "c", dx=-0.24, dy=1.05)

    h, lab = ax1.get_legend_handles_labels()
    leg = fig.legend(h, lab, loc="upper center", ncol=5, fontsize=5.35,
                     bbox_to_anchor=(0.52, 0.995), handlelength=1.55, columnspacing=0.72,
                     handletextpad=0.30, frameon=True, facecolor="#F8FAFC", edgecolor=S.BORDER)
    leg.get_frame().set_linewidth(0.55)

    fig.savefig(OUT / "fig_canvas_oracle.png")
    plt.close(fig)
    print("WROTE", OUT / "fig_canvas_oracle.png")


if __name__ == "__main__":
    make_fig_sota()
    make_fig_valcal_sota()
    make_fig_uccmc()
    make_fig_canvas_oracle()
