#!/usr/bin/env python3
"""fig_sota.png: unified-detector comparison of six trackers with and
without CMC (data: figdata/v3/sota.json from make_sota.py).

  (a, b) DetA (x) vs AssA (y), detection-averaged over the benchmark, one
         arrow per tracker from no CMC (open marker) to CMC (filled);
         dotted curves sqrt(DetA*AssA) = const approximate HOTA. Both
         panels use the same axis spans, so arrow lengths are comparable.
  (c, d) per-sequence HOTA gain (CMC - none, points): grey dots are the
         sequences, the bar is the mean with its sequence-bootstrap 95%
         interval; both panels share the x-axis. Text: sequences improved /
         all, and the Wilcoxon p, Holm-adjusted over the six trackers.
Trackers carry colour and marker shape, so identity does not rest on
colour alone.

Style and palette as figs_v3.py (dataviz slots 1-6, validated; every
series is also directly labelled, so identity never rests on colour).
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import figs_v3 as base  # noqa: F401  (sets rcParams)
from figs_v3 import DATA, INK, INK2, MM, OUT, W_FULL, panel_letter

COL = {"bytetrack": "#257de0", "ocsort": "#f47230", "botsort": "#00b894",
       "deepocsort": "#f2a600", "hybridsort": "#ee7fac",
       "boosttrack": "#008a17"}
ORDER = ["bytetrack", "ocsort", "botsort", "deepocsort", "hybridsort",
         "boosttrack"]
SPAN_X, SPAN_Y = 18.0, 18.0
LIM = {"vd": (23.0, 46.5), "ua": (29.0, 49.0)}       # lower-left corners
MARK = {"bytetrack": "o", "ocsort": "s", "botsort": "^", "deepocsort": "D",
        "hybridsort": "v", "boosttrack": "P"}


def fmt_p(p):
    return "$p<0.001$" if p < 0.001 else \
        f"$p={p:.3f}$" if p < 0.01 else f"$p={p:.2f}$"


def arrows(ax, bk, d, ylabel=True):
    x0, y0 = LIM[bk]
    gx = np.linspace(x0, x0 + SPAN_X, 400)
    for h in range(30, 60, 5):
        gy = h * h / gx
        m = (gy >= y0) & (gy <= y0 + SPAN_Y)
        if m.sum() < 2:
            continue
        ax.plot(gx[m], gy[m], ls=":", lw=0.6, color=INK2, zorder=1)
        i = np.where(m)[0][0]                      # top end of the curve
        if gy[i] > y0 + SPAN_Y - 0.6:
            ax.text(gx[i] + 0.25, y0 + SPAN_Y - 0.25,
                    ("HOTA " if h == 40 else "") + f"{h}", fontsize=5.8,
                    color=INK2, ha="left", va="top")
    tr = d["trackers"]
    for t in ORDER:
        a, b = tr[t]["none"], tr[t]["cmc"]
        xa, ya, xb, yb = (100 * a["DetA"], 100 * a["AssA"],
                          100 * b["DetA"], 100 * b["AssA"])
        c = COL[t]
        ax.annotate("", xy=(xb, yb), xytext=(xa, ya),
                    arrowprops=dict(arrowstyle="-|>", lw=1.0, color=c,
                                    shrinkA=2.8, shrinkB=2.8,
                                    mutation_scale=6), zorder=3)
        ax.plot(xa, ya, MARK[t], ms=4, mfc="white", mec=c, mew=1.0,
                zorder=4)
        ax.plot(xb, yb, MARK[t], ms=4, color=c, mec="white", mew=0.4,
                zorder=5, label=tr[t]["name"])
    s = tr["sfsort"]["none"]
    ax.plot(100 * s["DetA"], 100 * s["AssA"], "X", ms=4.2, mfc="white",
            mec=INK2, mew=0.9, zorder=4, label="SFSORT (no CMC hook)")
    ax.set_xlim(x0, x0 + SPAN_X)
    ax.set_ylim(y0, y0 + SPAN_Y)
    ax.set_aspect("equal")
    ax.set_xlabel("DetA (%)")
    if ylabel:
        ax.set_ylabel("AssA (%)")
    ax.set_title(d["title"], fontsize=7.5, color=INK, pad=3)


def gains(ax, bk, d, show_names):
    tr = d["trackers"]
    rng = np.random.default_rng(1)
    for i, t in enumerate(ORDER):
        y = len(ORDER) - 1 - i
        v = np.array(tr[t]["dHOTA_seq"])
        ax.scatter(v, y - 0.12 + rng.uniform(-0.15, 0.15, len(v)), s=5,
                   color=INK2, alpha=0.55, lw=0, zorder=2)
        lo, hi = tr[t]["ci95_mean_dHOTA_seq"]
        m = tr[t]["mean_dHOTA_seq"]
        ax.plot([lo, hi], [y + 0.25, y + 0.25], color=COL[t], lw=1.6,
                solid_capstyle="butt", zorder=3)
        ax.plot(m, y + 0.25, MARK[t], ms=3.8, color=COL[t], mec=INK,
                mew=0.4, zorder=4)
        ax.text(17.7, y + 0.3, f"{tr[t]['n_pos']}/{tr[t]['n']}, "
                + fmt_p(tr[t]["p_holm"]), fontsize=5.6, color=INK,
                ha="right", va="center")
    ax.axvline(0, color=INK, lw=0.6, zorder=1)
    ax.set_yticks(range(len(ORDER)))
    ax.set_yticklabels([tr[t]["name"] for t in ORDER[::-1]] if show_names
                       else [""] * len(ORDER))
    ax.set_ylim(-0.55, len(ORDER) - 0.3)
    ax.set_xlim(-4, 18)
    ax.set_xlabel(r"$\Delta$HOTA per sequence (points)")
    ax.grid(axis="y", visible=False)
    ax.set_title(d["title"], fontsize=7.5, color=INK, pad=3)


def main():
    d = json.load(open(DATA / "sota.json"))
    fig = plt.figure(figsize=(W_FULL, 140 * MM))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.82], hspace=0.62,
                          wspace=0.12, left=0.15, right=0.98, top=0.96,
                          bottom=0.06)
    axa, axb = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    axc, axd = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    arrows(axa, "vd", d["vd"])
    arrows(axb, "ua", d["ua"], ylabel=False)
    h, lab = axa.get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=4, fontsize=6.3,
               bbox_to_anchor=(0.565, 0.505), handletextpad=0.3,
               columnspacing=1.2, title="open marker: no CMC; filled: CMC "
               "(arrow: effect of CMC)", title_fontsize=6.3)
    gains(axc, "vd", d["vd"], True)
    gains(axd, "ua", d["ua"], False)
    for ax, s in zip((axa, axb, axc, axd), "abcd"):
        panel_letter(ax, s)
    fig.savefig(OUT / "fig_sota.png")
    plt.close(fig)
    print("fig_sota.png written")


if __name__ == "__main__":
    main()
