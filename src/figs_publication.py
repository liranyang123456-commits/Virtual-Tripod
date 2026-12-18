#!/usr/bin/env python3
"""Supplementary figures in unified Nature/IJCV style (matching ijcv_style.py).

Outputs (overwrite in place, LaTeX filenames unchanged):
  paper/figs/expA_fig1_v3.png  -- 3D GT pose dose-degradation (Supp. Fig. S1)
  paper/figs/expC_fig.png      -- GT-pose pixel-compensation ceiling (Supp. Fig. S2)
  paper/figs/expE5_dose.png    -- Val/train split CMC dose-response
"""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import ijcv_style as S

ROOT = S.ROOT
DATA = ROOT / "figdata" if (ROOT / "figdata").exists() else ROOT / "results"
OUT = S.OUT
W_FULL = S.W_FULL
MM = S.MM


def figA():
    clips = json.loads((DATA / "expA_results_v3.json").read_text(encoding="utf-8"))
    fam = lambda c: "Kite" if c["scene"] in ("cloudy", "foggy", "sunny", "sunset") else "PLE"

    def med(c):
        v = np.asarray(c["ious"], float)[-10:]
        v = v[np.isfinite(v)]
        return float(np.median(v)) if len(v) else 0.0

    tracked = [c for c in clips if med(c) >= 0.05]
    n_ok, n_fail = len(tracked), len(clips) - len(tracked)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(W_FULL, 48 * MM),
                                 gridspec_kw={"wspace": 0.34})
    S.style_axis(a1, "y")
    S.style_axis(a2, "y")

    x = np.array([float(c["dose_median"]) for c in tracked])
    y = np.array([med(c) for c in tracked])
    a1.scatter(x, y, s=11, facecolor="#64748B", edgecolor="none", alpha=0.55,
               zorder=2, label=f"Tracked clips (n={n_ok})")
    r = float(np.corrcoef(x, y)[0, 1])

    pair = {}
    for c in tracked:
        if fam(c) == "Kite" and c["traj"][-2:] in ("10", "20"):
            pair.setdefault(c["traj"][-2:], {})[c["scene"]] = med(c)
    scenes = sorted(set(pair.get("10", {})) & set(pair.get("20", [])))
    for w in scenes:
        a1.plot([0.089, 0.458], [pair["10"][w], pair["20"][w]],
                color=S.BLUE, lw=1.25, alpha=0.88, zorder=3, marker="o",
                ms=3.6, markeredgecolor="white", markeredgewidth=0.4)
    a1.plot([], [], color=S.BLUE, lw=1.25, marker="o", ms=3.6,
            label=f"Matched Kite pair ({len(scenes)} weathers)")
    a1.annotate(r"0.92 $\to$ 0.76", xy=(0.452, 0.755), xytext=(0.20, 0.56),
                fontsize=6.2, fontweight="bold", color=S.BLUE,
                arrowprops=dict(arrowstyle="-|>", color=S.BLUE, lw=0.75, shrinkA=1, shrinkB=2))
    a1.text(0.97, 0.06, f"Pooled r = {r:+.2f}", transform=a1.transAxes,
            fontsize=6.0, fontweight="bold", ha="right", color=S.NAVY)
    a1.set_xlabel("GT ego angular velocity (rad/s)")
    a1.set_ylabel("SAM 2 IoU (last 10 frames)")
    a1.set_ylim(-0.03, 1.03)
    a1.legend(loc="lower left", bbox_to_anchor=(0.02, 0.16), fontsize=5.7, borderaxespad=0)
    S.panel_letter(a1, "a", dx=-0.18, dy=1.04)

    dv = np.array([float(c["dose_median"]) for c in tracked])
    lo, mid = np.percentile(dv, [100 / 3, 200 / 3])
    frames = np.arange(1, 61)
    terciles = [
        ("Low dose",  S.TEAL,  dv <= lo),
        ("Mid dose",  S.BLUE,  (dv > lo) & (dv <= mid)),
        ("High dose", S.VERM,  dv > mid),
    ]
    for name, col, mask in terciles:
        rows = [np.nan_to_num(np.asarray(c["ious"], float), nan=0.0)
                for c, ok in zip(tracked, mask) if ok]
        L = min(len(r_) for r_ in rows)
        M = np.vstack([r_[:L] for r_ in rows])
        mu = M.mean(axis=0)
        se = M.std(axis=0) / np.sqrt(len(rows))
        a2.plot(frames[:L], mu, color=col, lw=1.55, label=name, zorder=3)
        a2.fill_between(frames[:L], mu - se, mu + se, color=col, lw=0, alpha=0.14, zorder=2)
    a2.set_xlabel("Frame index")
    a2.set_ylabel("Mean SAM 2 IoU")
    a2.set_ylim(0.0, 1.02)
    a2.legend(loc="lower left", bbox_to_anchor=(0.04, 0.06), fontsize=5.8, borderaxespad=0)
    S.panel_letter(a2, "b", dx=-0.24, dy=1.06)

    fig.savefig(OUT / "expA_fig1_v3.png")
    plt.close(fig)
    print(f"WROTE expA_fig1_v3.png ({len(clips)} clips, {n_ok} tracked, {n_fail} init-fail)")


def figC():
    cl = json.loads((DATA / "expC_results.json").read_text(encoding="utf-8"))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(W_FULL, 49 * MM),
                                 gridspec_kw={"wspace": 0.44})
    S.style_axis(a1, "y")
    S.style_axis(a2, None)
    a2.grid(True, linestyle="-", lw=0.45, color="#CBD5E1", alpha=0.60, zorder=0)

    best = max(cl, key=lambda c: (c["dose"] if isinstance(c["dose"], float) else 0))
    raw = np.asarray(best["iou_raw"], float)
    comp = np.asarray(best["iou_comp"], float)
    n = min(len(raw), len(comp))
    a1.plot(np.arange(1, n + 1), raw[:n], color=S.VERM, lw=1.5, label="Uncompensated (raw)")
    a1.plot(np.arange(1, n + 1), comp[:n], color=S.BLUE, lw=1.5, ls="--", label="GT-pose homography warp")
    a1.set_xlabel("Frame index")
    a1.set_ylabel("SAM 2 IoU")
    a1.set_ylim(0.0, 1.02)
    a1.legend(loc="lower left", bbox_to_anchor=(0.03, 0.15), fontsize=5.6, borderaxespad=0)
    a1.text(0.97, 0.06, f"{best['scene']}/{best['traj'][-4:]}", transform=a1.transAxes,
            fontsize=5.8, ha="right", color=S.INK2, fontweight="bold")
    S.panel_letter(a1, "a", dx=-0.18, dy=1.04)

    lim = [0.0, 1.0]
    a2.plot(lim, lim, color="#64748B", lw=0.85, ls=":", zorder=1)
    for family, col, mk in (("Kite", S.BLUE, "o"), ("PLE", S.TEAL, "s")):
        xs, ys = [], []
        for c in cl:
            f = "Kite" if c["scene"] in ("cloudy", "foggy", "sunny", "sunset") else "PLE"
            if f != family:
                continue
            r = np.asarray(c["iou_raw"], float)
            k = np.asarray(c["iou_comp"], float)
            m = np.isfinite(r) & np.isfinite(k)
            if m.sum() < 10:
                continue
            xs.append(float(np.median(r[m])))
            ys.append(float(np.median(k[m])))
        a2.scatter(xs, ys, s=18, facecolor=col, edgecolor="white", alpha=0.86,
                   lw=0.45, marker=mk, zorder=3, label=family)
    a2.set_xlim(*lim)
    a2.set_ylim(*lim)
    a2.set_xlabel("Median IoU (uncompensated)")
    a2.set_ylabel("Median IoU (GT-pose compensated)")
    a2.text(0.05, 0.92, "Diagonal: zero gain", transform=a2.transAxes,
            fontsize=5.7, color=S.INK2)
    a2.legend(loc="lower right", fontsize=5.8, borderaxespad=0.35)
    S.panel_letter(a2, "b", dx=-0.24, dy=1.06)

    fig.savefig(OUT / "expC_fig.png")
    plt.close(fig)
    print("WROTE expC_fig.png")


def figE5():
    d = json.loads((DATA / "expE5_v2_dose_full.json").read_text(encoding="utf-8"))
    t = d["speed"]
    nb = len(t["nGT"])
    xs = np.arange(1, nb + 1)
    get = lambda key, arm: np.array([t["mota"][str(k)][arm] for k in range(nb)])
    off = get("mota", "off")
    gated = get("mota", "gated")
    lo = np.array([t["delta"][str(k)]["gated-off"][1] for k in range(nb)])
    hi = np.array([t["delta"][str(k)]["gated-off"][2] for k in range(nb)])
    doses = t["dose"]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(W_FULL, 48 * MM),
                                 gridspec_kw={"wspace": 0.34})
    S.style_axis(a1, "y")
    S.style_axis(a2, "y")

    a1.fill_between(xs, off + lo, off + hi, color=S.BLUE, lw=0, alpha=0.16, label="95% CI of gain")
    a1.plot(xs, off, color=S.VERM, lw=1.55, ls="--", marker="o", ms=3.5,
            mfc="white", mec=S.VERM, mew=1.1, label="No CMC")
    a1.plot(xs, gated, color=S.BLUE, lw=1.55, marker="s", ms=3.5,
            markeredgecolor="white", markeredgewidth=0.45, label="SOF CMC")
    a1.set_xticks(xs)
    a1.set_xticklabels([f"{x:.2f}" for x in doses])
    a1.set_xlabel("Ego-speed quintile mean (px/frame)")
    a1.set_ylabel("Pooled MOTA")
    a1.legend(loc="lower left", fontsize=5.7, borderaxespad=0.25)
    S.panel_letter(a1, "a", dx=-0.18, dy=1.04)

    rows_val = d.get("hl_rows", [])
    rows_tr = d.get("extra_rows", [])
    a2.axhline(0, color=S.NAVY, lw=0.7)
    if rows_tr:
        tx = np.array([r["dose_hi"] for r in rows_tr])
        ty = np.array([r.get("gain_hi_gated-off", np.nan) for r in rows_tr])
        ok = np.isfinite(tx) & np.isfinite(ty) & (tx > 0)
        a2.scatter(tx[ok], ty[ok], s=11, facecolor="none", edgecolor="#64748B",
                   lw=0.75, zorder=2, label="Train split")
    if rows_val:
        vx = np.array([r["dose_hi"] for r in rows_val])
        vy = np.array([r.get("gain_hi_gated-off", np.nan) for r in rows_val])
        ok = np.isfinite(vx) & np.isfinite(vy) & (vx > 0)
        a2.scatter(vx[ok], vy[ok], s=18, facecolor=S.BLUE, edgecolor="white",
                   lw=0.5, zorder=3, label="Val split")
    a2.set_xscale("log")
    a2.set_xlabel("High-dose half ego speed (px/frame, log)")
    a2.set_ylabel(r"$\Delta$MOTA (CMC $-$ No CMC)")
    a2.legend(loc="upper left", fontsize=5.7, borderaxespad=0.25)
    S.panel_letter(a2, "b", dx=-0.24, dy=1.06)

    fig.savefig(OUT / "expE5_dose.png")
    plt.close(fig)
    print("WROTE expE5_dose.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    figA()
    figC()
    figE5()
