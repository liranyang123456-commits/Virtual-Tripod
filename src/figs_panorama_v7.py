#!/usr/bin/env python3
"""Generate panoramic 10-tracker SOTA table, 3-panel panoramic figure, and
9-tracker UC-CMC table/figure for the IJCV manuscript.

Outputs:
  paper/tables/tab_panorama_sota.tex : Unified 10-tracker VisDrone + 7-tracker UAVDT table
  paper/figs/fig_panorama_sota.png   : 3-panel DetA-AssA, paired dHOTA CIs, and low-FPS UC-CMC
  paper/tables/tab_uccmc_td.tex      : 9-tracker subsampling + 6-tracker rotation-noise table
  paper/figs/fig_uccmc.png           : 9-tracker low-FPS scalability + lever-arm vs constant gate
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

import figs_v3 as base  # noqa: F401
from figs_v3 import DATA, INK, INK2, MM, OUT, W_FULL, panel_letter

ROOT = Path(__file__).resolve().parent.parent
UC_DIR = DATA / "uccmc_td"
TAB = ROOT / "paper" / "tables" if (ROOT / "paper" / "tables").exists() else ROOT / "paper_tables"
TAB.mkdir(parents=True, exist_ok=True)

CORE_ORDER = ["bytetrack", "ocsort", "botsort", "deepocsort", "hybridsort", "boosttrack"]
EXT_ORDER = ["strongsort", "occluboost", "tracktrack"]
ALL9 = CORE_ORDER + EXT_ORDER

NAME = {
    "bytetrack": "ByteTrack",
    "ocsort": "OC-SORT",
    "botsort": "BoT-SORT",
    "deepocsort": "Deep OC-SORT",
    "hybridsort": "Hybrid-SORT",
    "boosttrack": "BoostTrack",
    "strongsort": "StrongSORT",
    "occluboost": "OccluBoost",
    "tracktrack": "TrackTrack",
    "sfsort": "SFSORT",
}

COL = {
    "bytetrack": "#257de0",
    "ocsort": "#f47230",
    "botsort": "#00b894",
    "deepocsort": "#f2a600",
    "hybridsort": "#ee7fac",
    "boosttrack": "#008a17",
    "strongsort": "#7b61ff",
    "occluboost": "#c94c4c",
    "tracktrack": "#1b4965",
}

MARK = {
    "bytetrack": "o",
    "ocsort": "s",
    "botsort": "^",
    "deepocsort": "D",
    "hybridsort": "p",
    "boosttrack": "P",
    "strongsort": "h",
    "occluboost": "X",
    "tracktrack": "*",
}


def load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def sfmt(x: float, nd: int = 1) -> str:
    return f"{x:+.{nd}f}".replace("-", "$-$")


def pfmt(p: float) -> str:
    if p < 0.001:
        return r"$<$0.001"
    return f"{p:.3f}"


def seq_wilcoxon(a_ps: dict, b_ps: dict):
    seqs = sorted(a_ps)
    g = np.array([100.0 * (a_ps[s]["HOTA"] - b_ps[s]["HOTA"]) for s in seqs])
    nz = g[np.abs(g) > 1e-9]
    p = float(wilcoxon(nz).pvalue) if len(nz) >= 2 else 1.0
    rng = np.random.default_rng(42)
    boot = rng.choice(g, size=(10000, len(g)), replace=True).mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return g, float(g.mean()), (float(lo), float(hi)), int((g > 1e-9).sum()), len(g), p


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running = max(running, val)
        adj[idx] = running
    return adj.tolist()


def make_tab_panorama():
    sota = load_json(DATA / "sota.json")
    ext = load_json(DATA / "ext_sota_report.json")
    uc_fr = load_json(UC_DIR / "uccmc_report_fullrate.json")

    rows = []
    rows.append(r"\multicolumn{10}{@{}l}{\emph{(a) VisDrone2019-MOT test-dev ($n=17$; shared YOLO11l, 1280\,px)}} \\")

    vd_rows_data = []
    for tr in CORE_ORDER:
        t = sota["vd"]["trackers"][tr]
        n, c = t["none"], t["cmc"]
        u = uc_fr[tr]["uc_fcb_k2"]
        vd_rows_data.append((tr, False, n, c, u, t["n_pos"], t["n"], t["p_wilcoxon"]))
    for tr in EXT_ORDER:
        arms = ext[tr]
        n, c, u = arms["off"]["det"], arms["sof"]["det"], arms["uc_fcb_k2"]["det"]
        _, _, _, npos, ntot, pv = seq_wilcoxon(arms["sof"]["per_seq"], arms["off"]["per_seq"])
        vd_rows_data.append((tr, True, n, c, u, npos, ntot, pv))

    best_hota = max(max(100 * c["HOTA"], 100 * u["HOTA"]) for _, _, _, c, u, *_ in vd_rows_data)
    best_assa = max(100 * c["AssA"] for _, _, _, c, *_ in vd_rows_data)
    best_deta = max(100 * c["DetA"] for _, _, _, c, *_ in vd_rows_data)
    best_mota = max(100 * c["MOTA"] for _, _, _, c, *_ in vd_rows_data)
    best_idf1 = max(100 * c["IDF1"] for _, _, _, c, *_ in vd_rows_data)
    best_idsw = min(c["IDSW"] for _, _, _, c, *_ in vd_rows_data)

    def bfmt(val, best, nd=1, lower=False):
        s = f"{val:.{nd}f}" if nd > 0 else f"{int(round(val))}"
        r_val, r_best = round(val, nd), round(best, nd)
        hit = (r_val <= r_best + 1e-9) if lower else (r_val >= r_best - 1e-9)
        return f"\\textbf{{{s}}}" if hit else s

    for idx, (tr, is_reid, n, c, u, npos, ntot, pv) in enumerate(vd_rows_data):
        if idx == len(CORE_ORDER):
            sfs = sota["vd"]["trackers"]["sfsort"]["none"]
            rows.append(
                f"SFSORT$^{{\\diamond}}$ & {100*sfs['HOTA']:.1f} & -- & -- & "
                f"{100*sfs['DetA']:.1f} & {100*sfs['AssA']:.1f} & {100*sfs['MOTA']:.1f} & {100*sfs['IDF1']:.1f} & "
                f"{sfs['IDSW']} & -- \\\\"
            )
            rows.append(r"\midrule")
        dh = 100 * (c["HOTA"] - n["HOTA"])
        h_sof = bfmt(100 * c["HOTA"], best_hota)
        h_uc = bfmt(100 * u["HOTA"], best_hota)
        d_c = bfmt(100 * c["DetA"], best_deta)
        a_c = bfmt(100 * c["AssA"], best_assa)
        m_c = bfmt(100 * c["MOTA"], best_mota)
        f_c = bfmt(100 * c["IDF1"], best_idf1)
        id_str = f"{n['IDSW']}$\\to${bfmt(c['IDSW'], best_idsw, 0, True)}"
        tname = NAME[tr] + ("+R" if is_reid else "")
        rows.append(
            f"{tname} & {100*n['HOTA']:.1f} & {h_sof} & {h_uc} & "
            f"{d_c} & {a_c} & {m_c} & {f_c} & {id_str} & "
            f"{sfmt(dh)} ({npos}/{ntot},{pfmt(pv)}) \\\\"
        )

    rows.append(r"\midrule")
    rows.append(r"\multicolumn{10}{@{}l}{\emph{(b) UAVDT-M test ($n=20$; shared YOLO11l, 1024\,px)}} \\")

    ua_data = []
    for tr in CORE_ORDER:
        t = sota["ua"]["trackers"][tr]
        ua_data.append((tr, t["none"], t["cmc"], t["n_pos"], t["n"], t["p_wilcoxon"]))
    ua_best_h = max(100 * c["HOTA"] for _, _, c, *_ in ua_data)
    ua_best_d = max(100 * c["DetA"] for _, _, c, *_ in ua_data)
    ua_best_a = max(100 * c["AssA"] for _, _, c, *_ in ua_data)
    ua_best_m = max(100 * c["MOTA"] for _, _, c, *_ in ua_data)
    ua_best_f = max(100 * c["IDF1"] for _, _, c, *_ in ua_data)
    ua_best_id = min(c["IDSW"] for _, _, c, *_ in ua_data)

    for tr, n, c, npos, ntot, pv in ua_data:
        dh = 100 * (c["HOTA"] - n["HOTA"])
        rows.append(
            f"{NAME[tr]} & {100*n['HOTA']:.1f} & {bfmt(100*c['HOTA'], ua_best_h)} & -- & "
            f"{bfmt(100*c['DetA'], ua_best_d)} & {bfmt(100*c['AssA'], ua_best_a)} & "
            f"{bfmt(100*c['MOTA'], ua_best_m)} & {bfmt(100*c['IDF1'], ua_best_f)} & "
            f"{n['IDSW']}$\\to${bfmt(c['IDSW'], ua_best_id, 0, True)} & "
            f"{sfmt(dh)} ({npos}/{ntot},{pfmt(pv)}) \\\\"
        )
    sfs_u = sota["ua"]["trackers"]["sfsort"]["none"]
    rows.append(
        f"SFSORT$^{{\\diamond}}$ & {100*sfs_u['HOTA']:.1f} & -- & -- & "
        f"{100*sfs_u['DetA']:.1f} & {100*sfs_u['AssA']:.1f} & {100*sfs_u['MOTA']:.1f} & {100*sfs_u['IDF1']:.1f} & "
        f"{sfs_u['IDSW']} & -- \\\\"
    )

    tex = "\n".join([
        "% generated by figs_panorama_v7.py from figdata/v3/{sota,ext_sota_report,uccmc_report_fullrate}.json",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrrcl@{}}",
        r"\toprule",
        r" & \multicolumn{3}{c}{HOTA (\%)$\uparrow$} & \multicolumn{4}{c}{With SOF + Sim.\ Proj.\ (Ours, \%)$\uparrow$} & IDSW$\downarrow$ & $\Delta$HOTA (SOF$-$Off) \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-8}",
        r"Tracker & Off & SOF$^{\ddagger}$ & UC (Ours) & DetA & AssA & MOTA & IDF1 & Off$\to$SOF & pts ($n_{+}$,$p$) \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular*}",
    ]) + "\n"
    (TAB / "tab_panorama_sota.tex").write_text(tex, encoding="utf-8", newline="\n")
    print("wrote", TAB / "tab_panorama_sota.tex")


def make_fig_panorama():
    sota = load_json(DATA / "sota.json")
    ext = load_json(DATA / "ext_sota_report.json")

    fig = plt.figure(figsize=(W_FULL, 134 * MM))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.02, 0.98], hspace=0.62, wspace=0.14,
                          left=0.14, right=0.98, top=0.96, bottom=0.065)
    axa = fig.add_subplot(gs[0, 0])
    axb = fig.add_subplot(gs[0, 1])
    axc = fig.add_subplot(gs[1, 0])
    axd = fig.add_subplot(gs[1, 1])

    # (a) VisDrone DetA vs AssA across ALL 9 compensable trackers + SFSORT
    x0, y0, sx, sy = 21.5, 47.0, 20.0, 20.0
    gx = np.linspace(x0, x0 + sx, 400)
    for h in range(30, 60, 5):
        gy = h * h / gx
        m = (gy >= y0) & (gy <= y0 + sy)
        if m.sum() >= 2:
            axa.plot(gx[m], gy[m], ls=":", lw=0.6, color=INK2, zorder=1)
            i = np.where(m)[0][0]
            if gy[i] > y0 + sy - 0.8:
                axa.text(gx[i] + 0.25, y0 + sy - 0.3, ("HOTA " if h == 40 else "") + f"{h}",
                         fontsize=5.5, color=INK2, ha="left", va="top")
    for tr in ALL9:
        if tr in CORE_ORDER:
            a = sota["vd"]["trackers"][tr]["none"]
            b = sota["vd"]["trackers"][tr]["cmc"]
        else:
            a = ext[tr]["off"]["det"]
            b = ext[tr]["sof"]["det"]
        xa, ya, xb, yb = 100 * a["DetA"], 100 * a["AssA"], 100 * b["DetA"], 100 * b["AssA"]
        c = COL[tr]
        axa.annotate("", xy=(xb, yb), xytext=(xa, ya),
                     arrowprops=dict(arrowstyle="-|>", lw=1.0, color=c,
                                     shrinkA=2.8, shrinkB=2.8, mutation_scale=5.8), zorder=3)
        axa.plot(xa, ya, MARK[tr], ms=3.9, mfc="white", mec=c, mew=0.95, zorder=4)
        axa.plot(xb, yb, MARK[tr], ms=4.1, color=c, mec="white", mew=0.4, zorder=5, label=NAME[tr])
    sfs = sota["vd"]["trackers"]["sfsort"]["none"]
    axa.plot(100 * sfs["DetA"], 100 * sfs["AssA"], "x", ms=4.3, color=INK2, mew=1.0,
             zorder=4, label="SFSORT (no CMC)")
    axa.set_xlim(x0, x0 + sx)
    axa.set_ylim(y0, y0 + sy)
    axa.set_aspect("equal")
    axa.set_xlabel("DetA (%)")
    axa.set_ylabel("AssA (%)")
    axa.set_title("VisDrone2019-MOT test-dev (9 trackers)", fontsize=7.2, color=INK, pad=3)

    # (b) UAVDT DetA vs AssA (6 core + SFSORT), same 20x20 span
    x0u, y0u = 28.0, 48.0
    gxu = np.linspace(x0u, x0u + sx, 400)
    for h in range(35, 65, 5):
        gy = h * h / gxu
        m = (gy >= y0u) & (gy <= y0u + sy)
        if m.sum() >= 2:
            axb.plot(gxu[m], gy[m], ls=":", lw=0.6, color=INK2, zorder=1)
            i = np.where(m)[0][0]
            if gy[i] > y0u + sy - 0.8:
                axb.text(gxu[i] + 0.25, y0u + sy - 0.3, ("HOTA " if h == 45 else "") + f"{h}",
                         fontsize=5.5, color=INK2, ha="left", va="top")
    for tr in CORE_ORDER:
        a = sota["ua"]["trackers"][tr]["none"]
        b = sota["ua"]["trackers"][tr]["cmc"]
        xa, ya, xb, yb = 100 * a["DetA"], 100 * a["AssA"], 100 * b["DetA"], 100 * b["AssA"]
        c = COL[tr]
        axb.annotate("", xy=(xb, yb), xytext=(xa, ya),
                     arrowprops=dict(arrowstyle="-|>", lw=1.0, color=c,
                                     shrinkA=2.5, shrinkB=2.5, mutation_scale=5.5), zorder=3)
        axb.plot(xa, ya, MARK[tr], ms=3.9, mfc="white", mec=c, mew=0.95, zorder=4)
        axb.plot(xb, yb, MARK[tr], ms=4.1, color=c, mec="white", mew=0.4, zorder=5)
    sfs_u = sota["ua"]["trackers"]["sfsort"]["none"]
    axb.plot(100 * sfs_u["DetA"], 100 * sfs_u["AssA"], "x", ms=4.3, color=INK2, mew=1.0, zorder=4)
    axb.set_xlim(x0u, x0u + sx)
    axb.set_ylim(y0u, y0u + sy)
    axb.set_aspect("equal")
    axb.set_xlabel("DetA (%)")
    axb.set_title("UAVDT-M test (6 core trackers)", fontsize=7.2, color=INK, pad=3)

    h, lab = axa.get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=5, fontsize=5.8,
               bbox_to_anchor=(0.555, 0.522), handletextpad=0.25, columnspacing=0.85,
               title="Open: no CMC; filled: exact-similarity SOF CMC (arrow = effect of compensation)",
               title_fontsize=5.8)

    # (c) VisDrone per-sequence dHOTA across ALL 9 trackers (Holm-adjusted over 9)
    vd_stats = []
    raw_ps = []
    for tr in ALL9:
        if tr in CORE_ORDER:
            t = sota["vd"]["trackers"][tr]
            v = np.array(t["dHOTA_seq"])
            m_val = t["mean_dHOTA_seq"]
            lo, hi = t["ci95_mean_dHOTA_seq"]
            npos, ntot, pv = t["n_pos"], t["n"], t["p_wilcoxon"]
        else:
            v, m_val, (lo, hi), npos, ntot, pv = seq_wilcoxon(
                ext[tr]["sof"]["per_seq"], ext[tr]["off"]["per_seq"]
            )
        vd_stats.append((tr, v, m_val, lo, hi, npos, ntot))
        raw_ps.append(pv)
    adj_ps = holm_adjust(raw_ps)
    rng = np.random.default_rng(1)
    for i, ((tr, v, m_val, lo, hi, npos, ntot), ph) in enumerate(zip(vd_stats, adj_ps)):
        y = len(ALL9) - 1 - i
        axc.scatter(v, y - 0.12 + rng.uniform(-0.14, 0.14, len(v)), s=4.2,
                    color=INK2, alpha=0.5, lw=0, zorder=2)
        axc.plot([lo, hi], [y + 0.22, y + 0.22], color=COL[tr], lw=1.45,
                 solid_capstyle="butt", zorder=3)
        axc.plot(m_val, y + 0.22, MARK[tr], ms=3.5, color=COL[tr], mec=INK, mew=0.35, zorder=4)
        p_txt = "$p<$0.001" if ph < 0.001 else f"$p$={ph:.3f}"
        axc.text(17.8, y + 0.18, f"{npos}/{ntot}, {p_txt}", fontsize=5.1, color=INK,
                 ha="right", va="center")
    axc.axvline(0, color=INK, lw=0.6, zorder=1)
    axc.set_yticks(range(len(ALL9)))
    axc.set_yticklabels([NAME[t] for t in ALL9[::-1]], fontsize=6.4)
    axc.set_ylim(-0.6, len(ALL9) - 0.25)
    axc.set_xlim(-3.5, 18.2)
    axc.set_xlabel(r"Per-sequence $\Delta$HOTA (pts)")
    axc.grid(axis="y", visible=False)
    axc.set_title("VisDrone2019-MOT (Holm-adj. over 9)", fontsize=7.0, color=INK, pad=3)

    # (d) UAVDT per-sequence dHOTA (6 core trackers, aligned to top 6 rows)
    for i, tr in enumerate(CORE_ORDER):
        t = sota["ua"]["trackers"][tr]
        y = len(ALL9) - 1 - i
        v = np.array(t["dHOTA_seq"])
        lo, hi = t["ci95_mean_dHOTA_seq"]
        m_val = t["mean_dHOTA_seq"]
        axd.scatter(v, y - 0.12 + rng.uniform(-0.14, 0.14, len(v)), s=4.2,
                    color=INK2, alpha=0.5, lw=0, zorder=2)
        axd.plot([lo, hi], [y + 0.22, y + 0.22], color=COL[tr], lw=1.45,
                 solid_capstyle="butt", zorder=3)
        axd.plot(m_val, y + 0.22, MARK[tr], ms=3.5, color=COL[tr], mec=INK, mew=0.35, zorder=4)
        ph = t["p_holm"]
        p_txt = f"$p$={ph:.2f}" if ph >= 0.01 else f"$p$={ph:.3f}"
        axd.text(17.8, y + 0.18, f"{t['n_pos']}/{t['n']}, {p_txt}", fontsize=5.1, color=INK,
                 ha="right", va="center")
    axd.axvline(0, color=INK, lw=0.6, zorder=1)
    axd.set_yticks(range(len(ALL9)))
    axd.set_yticklabels([""] * len(ALL9))
    axd.set_ylim(-0.6, len(ALL9) - 0.25)
    axd.set_xlim(-3.5, 18.2)
    axd.set_xlabel(r"Per-sequence $\Delta$HOTA (pts)")
    axd.grid(axis="y", visible=False)
    axd.set_title("UAVDT-M test (Holm-adj. over 6)", fontsize=7.0, color=INK, pad=3)
    axd.text(8.0, 1.0, "TOST equiv. to zero ($\\pm$0.5 pts):\n4 of 6 core trackers\n(high rel.-dose frames 9$\\times$ rarer)",
             fontsize=5.7, color=INK2, ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.35", fc="#f7f7f7", ec="#cccccc", lw=0.5))

    for ax, s in zip((axa, axb, axc, axd), "abcd"):
        panel_letter(ax, s)
    fig.savefig(OUT / "fig_sota.png")
    plt.close(fig)
    print("wrote", OUT / "fig_sota.png")


def make_uccmc_9trackers():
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

    # Build table with ALL 9 trackers in (a) and 6 core trackers in (b)
    star = lambda p: r"$^{*}$" if p < 0.05 else ""
    rows_a = []
    plot_seq_gains = {tr: [] for tr in ALL9}

    for tr in ALL9:
        nm = NAME[tr] + (r"$^{\dagger}$" if tr == "hybridsort" else "")
        h_cells = []
        d4_str = d8_str = p8_str = ""
        for k in (1, 2, 4, 8):
            if tr in CORE_ORDER:
                rec = core_reps[k][tr]
                sh = 100 * rec["sof"]["HOTA"]
                uh = 100 * rec["uc_fcb_k2"]["HOTA"]
                dm = rec["uc_fcb_k2"]["dHOTA_mean"]
                pv = rec["uc_fcb_k2"]["p"]
                npos, ntot = rec["uc_fcb_k2"]["n_pos"], rec["uc_fcb_k2"]["n"]
            else:
                arms = ext_reps[k][tr]
                sh = 100 * arms["sof"]["det"]["HOTA"]
                uh = 100 * arms["uc_fcb_k2"]["det"]["HOTA"]
                _, dm, _, npos, ntot, pv = seq_wilcoxon(arms["uc_fcb_k2"]["per_seq"], arms["sof"]["per_seq"])
            plot_seq_gains[tr].append(dm)
            h_cells.append(f"{sh:.1f}/{uh:.1f}")
            if k == 4:
                st = star(pv) if tr != "hybridsort" else ""
                d4_str = f"{sfmt(dm, 2)}{st}"
            if k == 8:
                st = star(pv) if tr != "hybridsort" else ""
                d8_str = f"{sfmt(dm, 2)}{st}"
                p8_str = f"{npos}/{ntot},{pfmt(pv)}"
        if tr == "strongsort":
            rows_a.append(r"\midrule")
        rows_a.append(f"{nm} & " + " & ".join(h_cells) + f" & {d4_str} & {d8_str} & {p8_str} \\\\")

    rows_b = []
    for tr in CORE_ORDER:
        nm = NAME[tr] + (r"$^{\dagger}$" if tr == "hybridsort" else "")
        cells = []
        for s in ("0.25", "0.5", "1", "2"):
            sn = 100 * nr[tr][f"sof_n{s}"]["HOTA"]
            un = 100 * nr[tr][f"ucn{s}"]["HOTA"]
            uk = [k for k in cg[s][tr] if k.startswith("ucg")][0]
            cgh = 100 * cg[s][tr][uk]["HOTA"]
            pv = cg[s][tr][f"ucn{s}"]["p"]
            sn_r, cg_r, un_r = round(sn, 1), round(cgh, 1), round(un, 1)
            mx = max(sn_r, cg_r, un_r)
            s_sn = f"\\textbf{{{sn:.1f}}}" if sn_r == mx else f"{sn:.1f}"
            s_cg = f"\\textbf{{{cgh:.1f}}}" if cg_r == mx else f"{cgh:.1f}"
            s_un = f"\\textbf{{{un:.1f}}}" if un_r == mx else f"{un:.1f}"
            st = star(pv) if (tr != "hybridsort" and un > cgh) else ""
            cells.append(f"{s_sn}/{s_cg}/{s_un}{st}")
        u2 = cg["2"][tr]["ucn2"]
        pcol = f"{u2['n_pos']}/{u2['n']},{pfmt(u2['p'])}"
        rows_b.append(f"{nm} & " + " & ".join(cells) + f" & {pcol} \\\\")

    tex = "\n".join([
        "% generated by figs_panorama_v7.py from figdata/v3/{uccmc_td,ext_sota*}.json",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lccccrrl@{}}",
        r"\toprule",
        r"\multicolumn{8}{@{}l}{\emph{(a) Frame subsampling (9 trackers): SOF / UC-CMC (Ours) HOTA and mean seq.\ $\Delta$HOTA (Ours$-$SOF)}} \\",
        r" & $k=1$ & $k=2$ & $k=4$ & $k=8$ & $\Delta_{k=4}$ & $\Delta_{k=8}$ & \\",
        r"Tracker & (1.2\,px) & (2.5\,px) & (4.0\,px) & (7.9\,px) & (pts) & (pts) & $n_{+}$,$p$ ($k{=}8$) \\",
        r"\midrule",
        *rows_a,
        r"\bottomrule",
        r"\end{tabular*}\\[1.0ex]",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lccccl@{}}",
        r"\toprule",
        r"\multicolumn{6}{@{}l}{\emph{(b) Warp rotation noise: SOF+noise / matched constant gate / UC-CMC (Ours) HOTA}} \\",
        r" & $\sigma=0.25^\circ$ & $\sigma=0.5^\circ$ & $\sigma=1^\circ$ & $\sigma=2^\circ$ & \\",
        r"Tracker & (3.2\,px) & (6.1\,px) & (12.2\,px) & (24.4\,px) & $n_{+}$, $p$ ($2^\circ$) \\",
        r"\midrule",
        *rows_b,
        r"\bottomrule",
        r"\end{tabular*}",
    ]) + "\n"
    (TAB / "tab_uccmc_td.tex").write_text(tex, encoding="utf-8", newline="\n")
    print("wrote", TAB / "tab_uccmc_td.tex")

    # Figure: 2 panels (a) ALL 9 trackers low-FPS scalability, (b) Rotation noise vs matched const gate
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_FULL, 54 * MM),
                                   gridspec_kw={"wspace": 0.36})
    ks = [1, 2, 4, 8]
    ax1.axhline(0.0, color=INK, lw=0.6, zorder=1)
    for tr in ALL9:
        ls = "--" if tr == "hybridsort" else ("-." if tr in EXT_ORDER else "-")
        lw = 1.05 if tr == "hybridsort" else 1.25
        ax1.plot(ks, plot_seq_gains[tr], color=COL[tr], ls=ls, lw=lw, marker=MARK[tr],
                 ms=3.5, markeredgecolor="white", markeredgewidth=0.45, zorder=3,
                 label=NAME[tr] + (" (DIoU)" if tr == "hybridsort" else ""))
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(ks)
    ax1.set_xticklabels(["1\n(1.2 px)", "2\n(2.5 px)", "4\n(4.0 px)", "8\n(7.9 px)"])
    ax1.minorticks_off()
    ax1.set_xlabel("Subsampling stride $k$ (median seq. dose)")
    ax1.set_ylabel(r"Mean seq. $\Delta$HOTA: UC-CMC (Ours) $-$ SOF (pts)")
    ax1.set_ylim(-0.22, 1.88)
    ax1.set_xlim(0.85, 9.5)
    ax1.legend(loc="upper left", ncol=2, fontsize=4.9, handlelength=1.4,
               labelspacing=0.22, handletextpad=0.28, columnspacing=0.65, borderaxespad=0.15)
    panel_letter(ax1, "a")

    sigs_s = ["0.25", "0.5", "1", "2"]
    sigs = np.array([0.25, 0.5, 1.0, 2.0])
    for tr, col, mk in (("bytetrack", COL["bytetrack"], "o"),
                        ("botsort", COL["botsort"], "^"),
                        ("boosttrack", COL["boosttrack"], "P")):
        y_sn = [100 * nr[tr][f"sof_n{s}"]["HOTA"] for s in sigs_s]
        y_un = [100 * nr[tr][f"ucn{s}"]["HOTA"] for s in sigs_s]
        y_cg = []
        for s in sigs_s:
            uk = [k for k in cg[s][tr] if k.startswith("ucg")][0]
            y_cg.append(100 * cg[s][tr][uk]["HOTA"])
        ax2.plot(sigs, y_un, color=col, lw=1.45, ls="-", marker=mk, ms=3.8,
                 markeredgecolor="white", markeredgewidth=0.5, zorder=4)
        ax2.plot(sigs, y_cg, color=col, lw=1.0, ls="--", marker=mk, ms=3.2,
                 mfc="white", mec=col, mew=0.8, zorder=3)
        ax2.plot(sigs, y_sn, color=col, lw=0.9, ls=":", marker=mk, ms=2.8, alpha=0.75, zorder=2)
        dy_map = {"bytetrack": 0.4, "botsort": 0.3, "boosttrack": -0.4}
        ax2.text(2.12, y_un[-1] + dy_map[tr], NAME[tr], color=col,
                 fontsize=5.9, ha="left", va="center", fontweight="bold")
    ax2.plot([], [], color=INK, lw=1.4, ls="-", label="UC-CMC (Ours, Eq. 12)")
    ax2.plot([], [], color=INK, lw=1.0, ls="--", label="Matched const. gate")
    ax2.plot([], [], color=INK, lw=0.9, ls=":", label="SOF + noise")
    ax2.legend(loc="lower left", fontsize=5.6, handlelength=1.75,
               labelspacing=0.25, handletextpad=0.35, borderaxespad=0.2)
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(sigs)
    ax2.set_xticklabels(["0.25", "0.5", "1", "2"])
    ax2.minorticks_off()
    ax2.set_xlabel(r"Added rotation noise $\sigma$ (deg/frame)")
    ax2.set_ylabel("HOTA (%)")
    ax2.set_xlim(0.21, 3.35)
    ax2.set_ylim(24.0, 48.5)
    panel_letter(ax2, "b")

    fig.savefig(OUT / "fig_uccmc.png")
    plt.close(fig)
    print("wrote", OUT / "fig_uccmc.png")


if __name__ == "__main__":
    make_tab_panorama()
    make_fig_panorama()
    make_uccmc_9trackers()
    valcal_p = DATA / "val_calibrated_sota_report.json"
    if valcal_p.exists():
        vc = load_json(valcal_p)["trackers"]
        label_map = [
            ("bytetrack", "ByteTrack", "track_thresh"),
            ("ocsort", "OC-SORT", "det_thresh"),
            ("botsort_reid", "BoT-SORT+R", "track_high_thresh"),
            ("deepocsort_reid", "Deep OC-SORT+R", "det_thresh"),
            ("hybridsort_reid", r"Hybrid-SORT+R$^{\dagger}$", "det_thresh"),
            ("boosttrack_reid", "BoostTrack+R", "det_thresh"),
            ("strongsort", "StrongSORT+R", "min_conf"),
            ("occluboost", "OccluBoost+R", "det_thresh"),
            ("tracktrack", "TrackTrack+R", "det_thr"),
        ]
        recs = []
        for key, nm, thr_key in label_map:
            rec = vc[key]
            um = rec["uc_mode"]
            k1 = rec["strides"]["k1"]
            k4 = rec["strides"]["k4"]
            k8 = rec["strides"]["k8"]
            thr_val = float(rec["val_selected_sof_cfg"][thr_key])
            recs.append((key, nm, f"{thr_val:.2f}", k1["off"], k1["sof"], k1[um], k4["uc_vs_sof"], k8["uc_vs_sof"]))

        best_h = max(round(100 * r[5]["HOTA"], 1) for r in recs)
        best_a = max(round(100 * r[5]["AssA"], 1) for r in recs)
        best_m = max(round(100 * r[5]["MOTA"], 1) for r in recs)
        best_f = max(round(100 * r[5]["IDF1"], 1) for r in recs)
        best_id = min(int(r[5]["IDSW"]) for r in recs)

        def b1(val, best):
            return f"\\textbf{{{val:.1f}}}" if round(val, 1) >= best - 1e-9 else f"{val:.1f}"

        vrows = []
        for key, nm, cstr, doff, dsof, duc, g4, g8 in recs:
            if key == "strongsort":
                vrows.append(r"\midrule")
            st4 = r"$^{*}$" if g4["p"] < 0.05 else ""
            st8 = r"$^{*}$" if g8["p"] < 0.05 else ""
            h_uc_s = b1(100 * duc["HOTA"], best_h)
            a_uc_s = b1(100 * duc["AssA"], best_a)
            m_uc_s = b1(100 * duc["MOTA"], best_m)
            f_uc_s = b1(100 * duc["IDF1"], best_f)
            id_uc = int(duc["IDSW"])
            id_s = f"{doff['IDSW']}$\\to$\\textbf{{{id_uc}}}" if id_uc <= best_id else f"{doff['IDSW']}$\\to${id_uc}"
            vrows.append(
                f"{nm} & {cstr} & {100*doff['HOTA']:.1f} & {100*dsof['HOTA']:.1f} & {h_uc_s} & "
                f"{a_uc_s} & {m_uc_s} & {f_uc_s} & {id_s} & "
                f"{sfmt(g4['dHOTA_seq_mean'], 2)}{st4}/{sfmt(g8['dHOTA_seq_mean'], 2)}{st8} \\\\"
            )
        vtex = "\n".join([
            "% generated by figs_panorama_v7.py from figdata/v3/val_calibrated_sota_report.json",
            r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcrrrrrrcc@{}}",
            r"\toprule",
            r" & Val & \multicolumn{3}{c}{HOTA (\%)$\uparrow$} & \multicolumn{3}{c}{With UC-CMC (Ours, \%)$\uparrow$} & IDSW$\downarrow$ & Ours$-$SOF \\",
            r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
            r"Tracker & $\tau_{\mathrm{det}}$ & Off & SOF$^{\ddagger}$ & UC (Ours) & AssA & MOTA & IDF1 & Off$\to$Ours & $\Delta_{k=4}$/$\Delta_{k=8}$ \\",
            r"\midrule",
            *vrows,
            r"\bottomrule",
            r"\end{tabular*}",
        ]) + "\n"
        (TAB / "tab_val_calibrated.tex").write_text(vtex, encoding="utf-8", newline="\n")
        print("wrote", TAB / "tab_val_calibrated.tex")
