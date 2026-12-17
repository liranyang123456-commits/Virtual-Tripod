#!/usr/bin/env python3
"""Detector recall per within-sequence dose bin (control for Sec. dose).

Recall proxy: fraction of evaluated GT boxes (after the benchmark's
ignore-region rule) matched at IoU >= 0.5 by a cached detection of the
same class with confidence >= --conf.  Bins are the within-sequence speed
quintiles and speed x acceleration cells of bench_analyze.py.
"""
import argparse
import json

import numpy as np

import bench_data
import bench_eval as be
from bench_analyze import dose_of, within_bins
from bench_prep import cache_dir, load_dets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--det-tag", required=True)
    ap.add_argument("--conf", type=float, default=0.6)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    seqs = bench_data.load(a.dataset, a.split)
    names = [s.name for s in seqs]
    dose = dose_of(a.dataset, a.split, names)
    hit_v = np.zeros(5)
    tot_v = np.zeros(5)
    hit_q = np.zeros(4)
    tot_q = np.zeros(4)
    for s in seqs:
        dets = load_dets(cache_dir(a.dataset, a.split) / "det" / a.det_tag /
                         f"{s.name}.npz")
        v, acc = dose[s.name]
        vb = within_bins(v, 5)
        q = np.full(len(v), -1)
        ok = np.isfinite(v) & np.isfinite(acc)
        if ok.sum() > 4:
            q[ok] = ((v[ok] > np.nanmedian(v[ok])).astype(int) * 2 +
                     (acc[ok] > np.nanmedian(acc[ok])).astype(int))
        ign = {}
        for r in s.ign:
            ign.setdefault(int(r[0]), []).append(r[1:5])
        for t in range(s.T):
            g = s.gt[s.gt[:, 0] == t]
            if not len(g):
                continue
            if t in ign and s.ign_rule == "mask50":
                g = g[be.ignore_keep(g[:, 2:6], ign[t], s.W, s.H)]
            d = dets[t]
            d = d[d[:, 4] >= a.conf]
            hit = 0
            for c in np.unique(g[:, 6]):
                gc = g[g[:, 6] == c, 2:6]
                dc = d[:, :4] if s.agnostic else d[d[:, 5] == c, :4]
                if len(dc):
                    hit += int((be.iou_xyxy(gc, dc).max(1) >= 0.5).sum())
            if vb[t] >= 0:
                hit_v[vb[t]] += hit
                tot_v[vb[t]] += len(g)
            if q[t] >= 0:
                hit_q[q[t]] += hit
                tot_q[q[t]] += len(g)
    rv = (hit_v / np.maximum(tot_v, 1)).round(4).tolist()
    rq = (hit_q / np.maximum(tot_q, 1)).round(4).tolist()
    print("recall per speed quintile:", rv)
    print("recall per quadrant (lv-la, lv-ha, hv-la, hv-ha):", rq)
    if a.out:
        json.dump({"conf": a.conf, "speed_quintiles": rv, "quadrants": rq,
                   "n_gt_speed": tot_v.astype(int).tolist(),
                   "n_gt_quad": tot_q.astype(int).tolist()},
                  open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
