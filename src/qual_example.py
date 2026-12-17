#!/usr/bin/env python3
"""Qualitative example: an identity switch at high ego-motion dose that CMC
avoids (ByteTrack, VisDrone2019-MOT test-dev, YOLO11l cache).

Selection is automatic and reproducible: among frames in the top
within-sequence dose quintile, pick the frame t that maximises
  IDSW_off[t] - IDSW_cmc[t]
(TrackEval per-frame CLEAR events of the two arms, summed over classes);
ties go to the larger dose. For the chosen frame, ground-truth objects are
matched to each arm's output in frames t-1 and t (IoU >= 0.5, same class,
Hungarian); objects whose matched track id changes in the no-CMC arm and
not in the CMC arm are highlighted.

Output: <out>.png (2 rows: no CMC / CMC; 2 columns: frame t-1 / t; crops
around the highlighted objects) and <out>.json (sequence, frame, dose, ids).
"""
import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment

import bench_data
from bench_analyze import dose_of, frame_ev, load_arm, within_bins
from bench_prep import cache_dir

BLUE, ORANGE, GREY, INK = "#257de0", "#f47230", "#bdbdbd", "#1A1A1A"


def read_mot(path):
    a = np.loadtxt(path, delimiter=",", ndmin=2)
    # frame(1-based), id, x, y, w, h, conf, cls
    return {"t": a[:, 0].astype(int) - 1, "id": a[:, 1].astype(int),
            "box": np.stack([a[:, 2], a[:, 3], a[:, 2] + a[:, 4],
                             a[:, 3] + a[:, 5]], 1),
            "cls": a[:, 7].astype(int)}


def iou(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    i = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    ua = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ub = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return i / (ua[:, None] + ub[None, :] - i + 1e-9)


def match(seq, mot, t):
    """{gt id: (track id, track box)} at frame t."""
    g = seq.gt[seq.gt[:, 0] == t]
    sel = mot["t"] == t
    pid, pbox, pcls = mot["id"][sel], mot["box"][sel], mot["cls"][sel]
    out = {}
    if not len(g) or not len(pid):
        return out
    m = iou(g[:, 2:6], pbox)
    m[g[:, 6][:, None] != pcls[None, :]] = 0
    r, c = linear_sum_assignment(-m)
    for i, j in zip(r, c):
        if m[i, j] >= 0.5:
            out[int(g[i, 1])] = (int(pid[j]), pbox[j])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--tracker", default="bytetrack")
    ap.add_argument("--cmc", default="sof")
    ap.add_argument("--out", required=True)
    ap.add_argument("--det-tag", default="v11l_1280")
    ap.add_argument("--radius", type=float, default=160.0)
    ap.add_argument("--max-obj", type=int, default=4)
    a = ap.parse_args()
    seqs = {s.name: s for s in bench_data.load("visdrone", "test-dev")}
    names = sorted(seqs)
    ev_off = frame_ev(load_arm(a.runs, f"{a.tracker}__off", names, "cw"))
    ev_cmc = frame_ev(load_arm(a.runs, f"{a.tracker}__{a.cmc}", names, "cw"))
    dose = dose_of("visdrone", "test-dev", names)
    cand = []
    for n in names:
        v = dose[n][0]
        top = within_bins(v, 5) == 4
        diff = ev_off[n][:, 3] - ev_cmc[n][:, 3]
        for t in np.flatnonzero(top & (diff > 0)):
            if t >= 1:
                cand.append((int(diff[t]), float(v[t]), n, int(t)))
    cand.sort(reverse=True)
    mots, best = {}, None
    for _, d_t, n, t in cand[:300]:
        seq = seqs[n]
        if n not in mots:
            mots[n] = {arm: read_mot(Path(a.runs) / f"{a.tracker}__{arm}" /
                                     f"{n}.txt") for arm in ("off", a.cmc)}
        mot = mots[n]
        m = {arm: (match(seq, mot[arm], t - 1), match(seq, mot[arm], t))
             for arm in mot}
        sw = [g for g in m["off"][0]
              if g in m["off"][1] and m["off"][0][g][0] != m["off"][1][g][0]
              and g in m[a.cmc][0] and g in m[a.cmc][1]
              and m[a.cmc][0][g][0] == m[a.cmc][1][g][0]]
        if sw and (best is None or (len(sw), d_t) > best[0]):
            best = ((len(sw), d_t), n, t, m, sw)
    if best is None:
        raise SystemExit("no switch resolved by CMC among the candidates")
    (_, d_t), n, t, m, sw = best
    seq, mot = seqs[n], mots[n]
    # zoom on the densest cluster of resolved switches (at most a.max_obj)
    cen = {g: (m["off"][1][g][1][:2] + m["off"][1][g][1][2:]) / 2
           for g in sw}
    hub = max(sw, key=lambda g: sum(np.hypot(*(cen[g] - cen[h])) < a.radius
                                    for h in sw))
    show = sorted(sw, key=lambda g: np.hypot(*(cen[g] - cen[hub])))
    show = [g for g in show
            if np.hypot(*(cen[g] - cen[hub])) < a.radius][:a.max_obj]
    W3 = np.load(cache_dir("visdrone", "test-dev") / "cmc" / a.det_tag /
                 a.cmc / f"{n}.npy")[t]          # maps frame t-1 -> t

    def warp_box(b, H):
        c = np.array([[b[0], b[1], 1], [b[2], b[1], 1], [b[0], b[3], 1],
                      [b[2], b[3], 1]], float) @ H.T
        c = c[:, :2] / c[:, 2:3]
        return np.r_[c.min(0), c.max(0)]

    prior = {"off": {g: m["off"][0][g][1] for g in show},
             a.cmc: {g: warp_box(m[a.cmc][0][g][1], W3) for g in show}}
    allb = np.array([b for arm in prior for b in prior[arm].values()] +
                    [m[arm][1][g][1] for arm in prior for g in show])
    x1, y1 = allb[:, :2].min(0)
    x2, y2 = allb[:, 2:].max(0)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half = max(x2 - x1, (y2 - y1) * 4 / 3) / 2 + 40
    X1, X2 = int(max(0, cx - half)), int(min(seq.W, cx + half))
    hh = (X2 - X1) * 3 / 4 / 2
    Y1, Y2 = int(max(0, cy - hh)), int(min(seq.H, cy + hh))
    img = cv2.cvtColor(cv2.imread(seq.frames[t]), cv2.COLOR_BGR2RGB)
    plt.rcParams.update({"font.family": "serif",
                         "font.serif": ["Times New Roman", "STIXGeneral"],
                         "font.size": 7.5})
    fig, axes = plt.subplots(1, 2, figsize=(122 / 25.4, 122 / 25.4 * 0.39),
                             gridspec_kw={"wspace": 0.04})
    arms = [("off", "no CMC"), (a.cmc, "CMC (SOF warp)")]
    stroke = [pe.withStroke(linewidth=1.5, foreground="black")]
    for ax, (arm, lab) in zip(axes, arms):
        ax.imshow(img[Y1:Y2, X1:X2])
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_linewidth(0.5)
        for g in show:
            p = prior[arm][g]
            ax.add_patch(plt.Rectangle((p[0] - X1, p[1] - Y1), p[2] - p[0],
                                       p[3] - p[1], fill=False, lw=0.9,
                                       ls=(0, (2.5, 1.5)), color="white"))
            pid0 = m[arm][0][g][0]
            pid, b = m[arm][1][g]
            col = BLUE if pid == pid0 else ORANGE
            ax.add_patch(plt.Rectangle((b[0] - X1, b[1] - Y1), b[2] - b[0],
                                       b[3] - b[1], fill=False, lw=1.2,
                                       color=col))
            ax.text(b[0] - X1, b[3] - Y1 + 2,
                    f"{pid0 % 1000000}$\\rightarrow${pid % 1000000}",
                    color="white", fontsize=6, ha="left", va="top",
                    path_effects=stroke)
        ax.set_title(lab, fontsize=7.5, color=INK, pad=2)
    fig.savefig(a.out + ".png", dpi=600, bbox_inches="tight",
                pad_inches=0.02)
    info = {"seq": n, "frame": t + 1, "dose": float(d_t),
            "idsw_off": int(ev_off[n][t, 3]), "idsw_cmc": int(ev_cmc[n][t, 3]),
            "switched_gt_ids": [int(g) for g in sw],
            "shown_gt_ids": [int(g) for g in show],
            "crop": [X1, Y1, X2, Y2]}
    json.dump(info, open(a.out + ".json", "w"), indent=1)
    print(info)


if __name__ == "__main__":
    main()
