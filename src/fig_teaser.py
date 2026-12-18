#!/usr/bin/env python3
"""Fig. 1 (b, c): the mechanism behind the benchmark difference.

(b) Identity switches per 1,000 ground-truth boxes for ByteTrack, with the
    frames of all test sequences pooled by their dose relative to object
    size, without and with CMC, on both benchmarks (log scale).
(c) Share of each benchmark's ground-truth boxes in each relative-dose bin.

Data: figdata/v3/rel_dose.json (written by src/rel_dose.py). The pooled
entry minus the VisDrone entry gives UAVDT's box counts per bin.
Output: paper/figs/fig_teaser.png.

Colour keeps the paper's convention (orange: no CMC, blue: CMC); the
benchmark is encoded by marker shape and line style, and every line is
labelled directly, so colour is never the only cue.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import figs_v3 as base  # noqa: E402,F401  (sets rcParams)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INK, INK2 = base.INK, base.INK2
BLUE, ORANGE = base.BLUE, base.ORANGE
GREY_D, GREY_L = "#4d4d4d", "#b3b3b3"
LABELS = ["<.05", ".05–.1", ".1–.25", ".25–.5", "≥.5"]


def main():
    rel = json.load(open(os.path.join(str(base.DATA), "rel_dose.json"), encoding="utf-8"))
    vd = rel["sets"]["visdrone"]["bins"]["bytetrack"]
    pooled = rel["pooled"]["bytetrack"]
    gt_vd = np.array(vd["gt"], float)
    gt_ua = np.array(pooled["gt"], float) - gt_vd
    ua = rel["sets"]["uavdt"]["bins"]["bytetrack"]
    assert np.allclose(np.array(ua["gt"], float), gt_ua), "UAVDT counts"
    x = np.arange(5)

    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.15),
                               gridspec_kw={"width_ratios": [1.25, 1]})
    fig.subplots_adjust(wspace=0.3)

    series = [  # (values, colour, marker, filled, linestyle, label)
        (vd["off"], ORANGE, "o", False, "-", "VisDrone, no CMC"),
        (ua["off"], ORANGE, "D", False, "--", "UAVDT, no CMC"),
        (vd["sof"], BLUE, "o", True, "-", "VisDrone, CMC"),
        (ua["sof"], BLUE, "D", True, "--", "UAVDT, CMC"),
    ]
    for y, c, m, filled, ls, lab in series:
        a.plot(x, y, ls=ls, color=c, lw=1.4, marker=m, ms=4.6 if m == "o" else 4.0,
               mfc=c if filled else "white", mec=c, mew=1.2, zorder=3,
               label=lab)
    a.set_yscale("log")
    a.set_ylim(0.2, 150)
    a.set_xticks(x)
    a.set_xticklabels(LABELS, fontsize=6.8)
    a.set_xlabel(r"Relative dose $\tilde d_t$ (camera motion / object size)")
    a.set_ylabel("ID switches per 1,000 boxes")
    a.grid(axis="y", which="major")
    a.set_xlim(-0.3, 5.75)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    # direct labels at the right end
    ends = {"VisDrone, no CMC": (vd["off"][-1], 1.0),
            "UAVDT, no CMC": (ua["off"][-1], 1.0),
            "VisDrone, CMC": (vd["sof"][-1], 0.78),
            "UAVDT, CMC": (ua["sof"][-1], 1.2)}
    for lab, (yv, f) in ends.items():
        a.annotate(lab, (4, yv), xytext=(4.12, yv * f), fontsize=6.0,
                   color=INK, va="center", ha="left", annotation_clip=False)
        base.panel_letter(a, "b")

    w = 0.38
    sv = 100 * gt_vd / gt_vd.sum()
    su = 100 * gt_ua / gt_ua.sum()
    b.bar(x - w / 2 - 0.01, sv, w, color=GREY_D, label="VisDrone test-dev",
          zorder=3)
    b.bar(x + w / 2 + 0.01, su, w, color=GREY_L, label="UAVDT test",
          hatch="////", edgecolor="white", lw=0, zorder=3)
    for i in range(2, 5):
        b.text(x[i] - w / 2 - 0.01, sv[i] + 1.5, f"{sv[i]:.1f}", fontsize=5.6,
               ha="center", color=INK)
        b.text(x[i] + w / 2 + 0.01, su[i] + 1.5, f"{su[i]:.1f}", fontsize=5.6,
               ha="center", color=INK)
    hv = 100 * gt_vd[2:].sum() / gt_vd.sum()
    hu = 100 * gt_ua[2:].sum() / gt_ua.sum()
    b.text(3.0, 52, f"boxes with $\\tilde d_t\\geq0.1$:\nVisDrone {hv:.1f}%\n"
           f"UAVDT {hu:.1f}%", fontsize=6.2, ha="center", color=INK,
           linespacing=1.25)
    b.set_xticks(x)
    b.set_xticklabels(LABELS, fontsize=6.8)
    b.set_xlabel(r"Relative dose $\tilde d_t$")
    b.set_ylabel("Share of ground-truth boxes (%)")
    b.set_ylim(0, 92)
    b.grid(axis="y")
    for s in ("top", "right"):
        b.spines[s].set_visible(False)
    b.legend(loc="upper right", fontsize=6.0, borderaxespad=0.2)
    base.panel_letter(b, "c")

    out = os.path.join(str(base.OUT), "fig_teaser.png")
    fig.savefig(out)
    print(out, f"VisDrone {hv:.2f}% UAVDT {hu:.2f}% ratio {hv / hu:.2f}")


if __name__ == "__main__":
    main()
