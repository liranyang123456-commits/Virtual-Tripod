#!/usr/bin/env python3
"""Generate UC-CMC test-dev figure (fig_uccmc.png) and LaTeX tables
(tab_uccmc_td.tex, tab_perclass.tex) matching the IJCV publication style
of figs_v3.py / figs_sota.py.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import figs_v3 as base  # noqa: F401 (applies Times/STIX 600 DPI rcParams)
from figs_v3 import DATA, INK, INK2, MM, OUT, W_FULL, panel_letter

ROOT = Path(__file__).resolve().parent.parent
UC_DIR = DATA / "uccmc_td"
TAB_DIR = ROOT / "paper" / "tables" if (ROOT / "paper" / "tables").exists() else ROOT / "paper_tables"
TAB_DIR.mkdir(parents=True, exist_ok=True)

COL = {
    "bytetrack": "#257de0",
    "ocsort": "#f47230",
    "botsort": "#00b894",
    "deepocsort": "#f2a600",
    "hybridsort": "#ee7fac",
    "boosttrack": "#008a17",
}
MARK = {
    "bytetrack": "o",
    "ocsort": "s",
    "botsort": "^",
    "deepocsort": "D",
    "hybridsort": "v",
    "boosttrack": "P",
}
NAME = {
    "bytetrack": "ByteTrack",
    "ocsort": "OC-SORT",
    "botsort": "BoT-SORT",
    "deepocsort": "Deep OC-SORT",
    "hybridsort": "Hybrid-SORT",
    "boosttrack": "BoostTrack",
}
ORDER = ["bytetrack", "ocsort", "botsort", "deepocsort", "hybridsort", "boosttrack"]


def load_uc(name):
    return json.loads((UC_DIR / name).read_text())


def make_fig_uccmc():
    fr = load_uc("uccmc_report_fullrate.json")
    s2 = load_uc("uccmc_report_td_s2.json")
    s4 = load_uc("uccmc_report_td_s4.json")
    s8 = load_uc("uccmc_report_td_s8.json")
    nr = load_uc("uccmc_report_noise.json")
    cg = {s: load_uc(f"uccmc_report_constgate_n{s}.json") for s in ("0.25", "0.5", "1", "2")}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_FULL, 52 * MM),
                                   gridspec_kw={"wspace": 0.36})

    # Panel (a): Subsampling k = 1, 2, 4, 8 -> mean per-seq dHOTA (uc_fcb_k2 - sof)
    ks = [1, 2, 4, 8]
    reps = [fr, s2, s4, s8]
    ax1.axhline(0.0, color=INK, lw=0.6, zorder=1)
    for tr in ORDER:
        ys = [r[tr]["uc_fcb_k2"]["dHOTA_mean"] for r in reps]
        ls = "--" if tr == "hybridsort" else "-"
        lw = 1.1 if tr == "hybridsort" else 1.35
        ax1.plot(ks, ys, color=COL[tr], ls=ls, lw=lw, marker=MARK[tr], ms=3.8,
                 markeredgecolor="white", markeredgewidth=0.5, zorder=3,
                 label=NAME[tr] + (" (DIoU)" if tr == "hybridsort" else ""))
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(ks)
    ax1.set_xticklabels(["1\n(1.2 px)", "2\n(2.5 px)", "4\n(4.0 px)", "8\n(7.9 px)"])
    ax1.minorticks_off()
    ax1.set_xlabel("Subsampling stride $k$ (median seq. dose)")
    ax1.set_ylabel(r"Mean seq. $\Delta$HOTA: UC-CMC (Ours) $-$ SOF (pts)")
    ax1.set_ylim(-0.25, 1.72)
    ax1.set_xlim(0.85, 9.5)
    ax1.legend(loc="upper left", fontsize=5.8, handlelength=1.6,
               labelspacing=0.25, handletextpad=0.35, borderaxespad=0.2)
    panel_letter(ax1, "a")

    # Panel (b): Rotation noise sigma = 0.25, 0.5, 1, 2 deg/frame
    # Show ByteTrack & BoT-SORT: SOF+noise vs Matched Const-Gate vs UC-CMC
    sigs_s = ["0.25", "0.5", "1", "2"]
    sigs = np.array([0.25, 0.5, 1.0, 2.0])
    for tr, col, mk, offset_y in (
        ("bytetrack", "#257de0", "o", 0.0),
        ("botsort", "#00b894", "^", 0.0),
        ("boosttrack", "#008a17", "P", 0.0),
    ):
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
        ax2.plot(sigs, y_sn, color=col, lw=0.9, ls=":", marker=mk, ms=2.8,
                 alpha=0.75, zorder=2)
        # Direct right-edge tracker label at sigma=2
        dy_map = {"bytetrack": 0.4, "botsort": 0.3, "boosttrack": -0.4}
        ax2.text(2.12, y_un[-1] + dy_map[tr], NAME[tr], color=col,
                 fontsize=6.0, ha="left", va="center", fontweight="bold")
    # Style legend in lower-left
    ax2.plot([], [], color=INK, lw=1.4, ls="-", label="UC-CMC (Ours, Eq. 12)")
    ax2.plot([], [], color=INK, lw=1.0, ls="--", label="Matched const. gate")
    ax2.plot([], [], color=INK, lw=0.9, ls=":", label="SOF + noise")
    ax2.legend(loc="lower left", fontsize=5.8, handlelength=1.8,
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

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig_uccmc.png")
    plt.close(fig)
    print("wrote", OUT / "fig_uccmc.png")


def pfmt(p):
    if p < 0.001:
        return r"$<$0.001"
    return f"{p:.3f}"


def sfmt(x):
    return f"{x:+.2f}".replace("-", "$-$")


def make_tab_uccmc():
    fr = load_uc("uccmc_report_fullrate.json")
    s2 = load_uc("uccmc_report_td_s2.json")
    s4 = load_uc("uccmc_report_td_s4.json")
    s8 = load_uc("uccmc_report_td_s8.json")
    nr = load_uc("uccmc_report_noise.json")
    cg = {s: load_uc(f"uccmc_report_constgate_n{s}.json") for s in ("0.25", "0.5", "1", "2")}

    star = lambda p: r"$^{*}$" if p < 0.05 else ""
    rows_a = []
    for tr in ORDER:
        nm = NAME[tr] + (r"$^{\dagger}$" if tr == "hybridsort" else "")
        h_cells = [f"{100*rep[tr]['sof']['HOTA']:.1f}/{100*rep[tr]['uc_fcb_k2']['HOTA']:.1f}"
                   for rep in (fr, s2, s4, s8)]
        d_cells = []
        for rep in (s4, s8):
            dh = rep[tr]["uc_fcb_k2"]["dHOTA_mean"]
            pv = rep[tr]["uc_fcb_k2"]["p"]
            st = star(pv) if tr != "hybridsort" else ""
            d_cells.append(f"{sfmt(dh)}{st}")
        u8 = s8[tr]["uc_fcb_k2"]
        pcol = f"{u8['n_pos']}/{u8['n']}, {pfmt(u8['p'])}"
        rows_a.append(f"{nm} & " + " & ".join(h_cells) + " & " + " & ".join(d_cells) + f" & {pcol} \\\\")

    rows_b = []
    for tr in ORDER:
        nm = NAME[tr] + (r"$^{\dagger}$" if tr == "hybridsort" else "")
        cells = []
        for s in ("0.25", "0.5", "1", "2"):
            sn = 100 * nr[tr][f"sof_n{s}"]["HOTA"]
            un = 100 * nr[tr][f"ucn{s}"]["HOTA"]
            uk = [k for k in cg[s][tr] if k.startswith("ucg")][0]
            cgh = 100 * cg[s][tr][uk]["HOTA"]
            pv = cg[s][tr][f"ucn{s}"]["p"]
            if tr != "hybridsort":
                cells.append(f"{sn:.1f}/{cgh:.1f}/\\textbf{{{un:.1f}}}{star(pv)}")
            else:
                cells.append(f"{sn:.1f}/{cgh:.1f}/{un:.1f}")
        u2 = cg["2"][tr]["ucn2"]
        pcol = f"{u2['n_pos']}/{u2['n']}, {pfmt(u2['p'])}"
        rows_b.append(f"{nm} & " + " & ".join(cells) + f" & {pcol} \\\\")

    tex = "\n".join([
        "% generated by figs_uccmc_v6.py from figdata/v3/uccmc_td/*.json",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lccccrrl@{}}",
        r"\toprule",
        r"\multicolumn{8}{@{}l}{\emph{(a) Frame subsampling: SOF / UC-CMC (Ours) HOTA and mean per-sequence $\Delta$HOTA}} \\",
        r" & $k=1$ & $k=2$ & $k=4$ & $k=8$ & $\Delta_{k=4}$ & $\Delta_{k=8}$ & \\",
        r"Tracker & (1.2\,px) & (2.5\,px) & (4.0\,px) & (7.9\,px) & (pts) & (pts) & $n_{+}$, $p$ ($k{=}8$) \\",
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
    (TAB_DIR / "tab_uccmc_td.tex").write_text(tex, encoding="utf-8", newline="\n")
    print("wrote", TAB_DIR / "tab_uccmc_td.tex")


def make_tab_perclass():
    pc = json.loads((DATA / "per_class_stratification_td.json").read_text())["classes"]
    rows = []
    for cid in ("1", "4", "5", "6", "9"):
        c = pc[cid]
        trs = c["trackers"]
        h0 = np.mean([100 * trs[t]["off"]["HOTA"] for t in ORDER])
        deta0 = np.mean([100 * trs[t]["off"]["DetA"] for t in ORDER])
        dh = np.mean([trs[t]["dHOTA"] for t in ORDER])
        da = np.mean([trs[t]["dAssA"] for t in ORDER])
        idsw_rel = np.mean([trs[t]["idsw_rel_pct"] for t in ORDER])
        rows.append(
            f"{c['name'].capitalize()} & {c['n_gt']:,} & {c['median_size_px']:.1f} & "
            f"{100*c['share_reldose_ge_0.1']:.1f}\\% & {100*c['share_reldose_ge_0.25']:.1f}\\% & "
            f"{deta0:.1f} & {h0:.1f} & {sfmt(dh)} & {sfmt(da)} & {idsw_rel:+.0f}\\% \\\\"
            .replace(",", "{,}").replace("-", "$-$")
        )
    tex = "\n".join([
        "% generated by figs_uccmc_v6.py from figdata/v3/per_class_stratification_td.json",
        r"\begin{tabular}{@{}lrrrrrrrrr@{}}",
        r"\toprule",
        r"Class & GT boxes & Size (px) & $\tilde d_t\ge0.1$ & $\tilde d_t\ge0.25$ & DetA$_{0}$ & HOTA$_{0}$ & $\Delta$HOTA & $\Delta$AssA & $\Delta$IDSW \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}",
    ]) + "\n"
    (TAB_DIR / "tab_perclass.tex").write_text(tex, encoding="utf-8", newline="\n")
    print("wrote", TAB_DIR / "tab_perclass.tex")


if __name__ == "__main__":
    make_fig_uccmc()
    make_tab_uccmc()
    make_tab_perclass()
