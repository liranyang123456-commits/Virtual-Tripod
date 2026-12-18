#!/usr/bin/env python3
"""Figures of draft v0.3 (standard-protocol tracking results).

Data: results/*.json (or figdata/v3/*.json), copied from the run directories
(bench_analyze.py, dump_dose.py outputs). Style follows
figs_publication.py (Times, no top/right spines, recessive grid, frameless
legend) and the dataviz palette (slot 1 blue, 2 orange, 3 aqua; validated
all-pairs; orange/aqua are below 3:1 contrast, so every series carries a
direct label and a distinct marker).

  fig_cmc_dose.png  (a) ID switches per 1000 GT boxes by within-sequence
                        dose quintile, with and without CMC (ByteTrack)
                    (b) per-sequence HOTA gain vs sequence median dose
  fig_noise.png     HOTA vs rotation noise added to the CMC warp
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "figdata" / "v3" if (ROOT / "figdata" / "v3").exists() else ROOT / "results"
TAB = ROOT / "paper" / "tables" if (ROOT / "paper" / "tables").exists() else ROOT / "paper_tables"
OUT = ROOT / "paper" / "figs" if (ROOT / "paper").exists() else ROOT / "figs"
OUT.mkdir(parents=True, exist_ok=True)

INK = "#1A1A1A"
INK2 = "#666666"
BLUE = "#257de0"       # with CMC / tracker 1
ORANGE = "#f47230"     # without CMC
AQUA = "#00b894"       # tracker 2
MM = 1 / 25.4
W_FULL = 122 * MM

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral"],
    "mathtext.fontset": "stix",
    "font.size": 7.5, "axes.labelsize": 8,
    "axes.linewidth": 0.6, "axes.edgecolor": INK, "axes.labelcolor": INK,
    "xtick.labelsize": 7, "ytick.labelsize": 7,
    "xtick.color": INK, "ytick.color": INK,
    "xtick.major.size": 2.4, "ytick.major.size": 2.4,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "legend.frameon": False, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.linestyle": "--", "grid.linewidth": 0.5,
    "grid.alpha": 0.18, "grid.color": INK,
    "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def load(name):
    return json.load(open(DATA / name))


def panel_letter(ax, s):
    ax.text(-0.16, 1.04, s, transform=ax.transAxes, fontsize=9,
            fontweight="bold", va="bottom", ha="left", color=INK)


def fig_dose():
    an = load("an_td_v11l_bytetrack_cmc.json")
    ds = load("td_dose_stats.json")
    arm = an["arms"]["bytetrack__sof"]
    q = np.array(ds["quintile_mean"])
    ref = np.array(arm["idsw_speed"]["idsw_ref"])
    cmc = np.array(arm["idsw_speed"]["idsw_arm"])
    fig, (a, b) = plt.subplots(1, 2, figsize=(W_FULL, 48 * MM),
                               gridspec_kw={"wspace": 0.42})
    # (a) ID switches per 1000 GT boxes per dose quintile
    a.plot(q, ref, color=ORANGE, lw=1.4, marker="o", ms=4,
           markeredgecolor="white", markeredgewidth=0.6, zorder=3)
    a.plot(q, cmc, color=BLUE, lw=1.4, marker="s", ms=4,
           markeredgecolor="white", markeredgewidth=0.6, zorder=3)
    a.set_xscale("log")
    a.set_xticks(q)
    a.set_xticklabels([f"{x:.1f}" if x < 9.5 else f"{x:.0f}" for x in q])
    a.minorticks_off()
    a.set_xlabel("Ego-motion dose (px/frame),\nwithin-sequence quintile mean")
    a.set_ylabel("ID switches per 1000 GT boxes")
    a.set_ylim(0, max(ref) * 1.18)
    a.text(q[-2], ref[-2] + 0.7, "no CMC", color=INK, ha="right",
           va="bottom", fontsize=7)
    a.text(q[-2], cmc[-2] - 0.5, "CMC", color=INK, ha="center",
           va="top", fontsize=7)
    # bracket between the two series at the top quintile
    xb = q[-1] * 1.18
    a.annotate("", xy=(xb, cmc[-1]), xytext=(xb, ref[-1]),
               arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.7,
                               shrinkA=1, shrinkB=1, mutation_scale=6))
    a.text(xb * 1.06, (ref[-1] + cmc[-1]) / 2,
           f"$-${100 * (1 - cmc[-1] / ref[-1]):.0f}%", ha="left",
           va="center", fontsize=7, color=INK2)
    a.set_xlim(q[0] / 1.25, q[-1] * 1.9)
    panel_letter(a, "a")
    # (b) per-sequence HOTA gain vs sequence median dose; UAVDT overlaid
    # when its analysis files are present
    sets = [("VisDrone", arm, ds, BLUE, "o")]
    if (DATA / "an_ua_v11l_bytetrack_cmc.json").exists():
        sets.append(("UAVDT",
                     load("an_ua_v11l_bytetrack_cmc.json")["arms"][
                         "bytetrack__sof"],
                     load("ua_dose_stats.json"), AQUA, "D"))
    b.axhline(0, color=INK, lw=0.6, zorder=1)
    xs, ys, notes = [], [], []
    for lab, arm_b, ds_b, col, mk in sets:
        gains = arm_b["seq_level"]["gains"]["HOTA"]
        names = sorted(gains)
        x = np.array([ds_b["per_seq"][n]["median"] for n in names])
        y = np.array([100 * gains[n] for n in names])
        b.scatter(x, y, s=16 if mk == "o" else 13, color=col, marker=mk,
                  edgecolor="white", linewidth=0.6, zorder=3, label=lab)
        sl = arm_b["seq_level"]["HOTA~median"]
        pstr = "<0.01" if sl["p"] < 0.01 else f"={sl['p']:.2f}"
        notes.append(f"{lab}: $\\rho$ = ${sl['rho']:.2f}$ ($p${pstr}), "
                     f"$n$ = {len(names)}")
        xs.append(x)
        ys.append(y)
    x, y = np.concatenate(xs), np.concatenate(ys)
    b.set_xscale("log")
    b.set_xlabel("Sequence median dose (px/frame)")
    b.set_ylabel(r"$\Delta$HOTA with CMC (points)")
    b.text(0.03, 0.97, "Spearman " + "\n".join(notes) if len(notes) == 1
           else "Spearman\n" + "\n".join(notes), transform=b.transAxes,
           ha="left", va="top", fontsize=6.5, color=INK, linespacing=1.3)
    if len(sets) > 1:
        # below the Spearman note, in the empty upper-left region
        b.legend(loc="upper left", bbox_to_anchor=(0.0, 0.72),
                 handletextpad=0.2, borderaxespad=0.2, fontsize=6.5)
    from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator
    ticks = [t for t in (0.125, 0.25, 0.5, 1, 2, 4, 8)
             if x.min() / 1.3 <= t <= x.max() * 1.3]
    b.xaxis.set_major_locator(FixedLocator(ticks))
    b.set_xticklabels([f"{t:g}" for t in ticks])
    b.xaxis.set_minor_locator(NullLocator())
    b.xaxis.set_minor_formatter(NullFormatter())
    b.set_ylim(min(-1.0, y.min() - 1), y.max() * 1.22)
    panel_letter(b, "b")
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig_cmc_dose.png")
    plt.close(fig)
    print("fig_cmc_dose.png: quintiles", q.round(2).tolist(),
          "ref", ref.round(1).tolist(), "cmc", cmc.round(1).tolist())


def fig_noise(trackers=(("bytetrack", "ByteTrack", BLUE, "o"),
                        ("ocsort", "OC-SORT", AQUA, "D"))):
    fig, ax = plt.subplots(figsize=(84 * MM, 52 * MM))
    sig = ["0.05", "0.1", "0.25", "0.5", "1", "2", "4"]
    s = np.array([float(v) for v in sig])
    drawn = 0
    for key, label, col, mk in trackers:
        p = DATA / f"an_td_v11l_{key}_noise.json"
        if not p.exists():
            continue
        an = load(p.name)["arms"]
        h = np.array([100 * an[f"{key}__sof_n{v}"]["det"]["HOTA"]
                      for v in sig])
        h0 = 100 * an[f"{key}__sof"]["det"]["HOTA"]
        hoff = 100 * an[f"{key}__off"]["det"]["HOTA"]
        ax.plot(s, h, color=col, lw=1.4, marker=mk, ms=4,
                markeredgecolor="white", markeredgewidth=0.6, zorder=3)
        ax.axhline(h0, color=col, lw=0.8, ls=":", zorder=2)
        ax.axhline(hoff, color=col, lw=0.8, ls="--", zorder=2)
        ax.text(4.3, hoff, f"{label}, no CMC", color=INK, fontsize=6.5,
                ha="left", va="center")
        ax.text(4.3, h0, f"{label}, CMC", color=INK, fontsize=6.5,
                ha="left", va="center")
        drawn += 1
    ax.set_xscale("log")
    ax.set_xticks(s)
    ax.set_xticklabels(sig)
    ax.minorticks_off()
    ax.set_xlabel(r"Rotation noise added to the warp, $\sigma$ (deg/frame)")
    ax.set_ylabel("HOTA (%)")
    ax.set_xlim(0.04, 4.2)
    fig.savefig(OUT / "fig_noise.png")
    plt.close(fig)
    print("fig_noise.png:", drawn, "tracker(s)")


if __name__ == "__main__":
    fig_dose()
    fig_noise()
