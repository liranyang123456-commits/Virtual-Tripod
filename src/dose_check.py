#!/usr/bin/env python3
"""Checks of the pose-free dose d_t (phase correlation, full-resolution
px/frame) used in the paper.

1. Agreement with an independent estimate: the displacement of the image
   centre under BoxMOT's SOF warp (cached, exact-similarity projected).
   Within-sequence Spearman correlation, and the median SOF/d ratio in each
   sequence's top within-sequence quintile of d.
2. Benchmark dose statistics, in native pixels and rescaled to a 1024-px
   frame width: median of sequence medians, share of frames above 5 px/frame
   (pooled over frames), and the mean dose of each within-sequence quintile
   (bench_analyze.within_bins, pooled over sequences).

  python dose_check.py --out dose_check.json
"""
import argparse
import json
import os

import numpy as np
from scipy.stats import spearmanr

import bench_data
from bench_analyze import within_bins
from bench_prep import cache_dir

SETS = (("visdrone", "test-dev"), ("uavdt", "test"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {}
    for ds, sp in SETS:
        root = cache_dir(ds, sp)
        tag = sorted(os.listdir(root / "cmc"))[0]
        rhos, ratio, med, allv, alln = [], [], [], [], []
        qsum, qn = np.zeros(5), np.zeros(5)
        for s in bench_data.load(ds, sp):
            z = np.load(root / "dose" / f"{s.name}.npz")
            full = np.hypot(z["vx"], z["vy"])
            full[0] = np.nan
            lab = within_bins(full, 5)
            for k in range(5):
                qsum[k] += np.nansum(full[lab == k])
                qn[k] += np.sum(lab == k)
            v = full[1:]
            M = np.load(root / "cmc" / tag / "sof" / f"{s.name}.npy")[1:]
            c = np.array([s.W / 2, s.H / 2, 1.0])
            P = M @ c
            cen = np.hypot(P[:, 0] - c[0], P[:, 1] - c[1])
            n = min(len(v), len(cen))
            v, cen = v[:n], cen[:n]
            ok = np.isfinite(v) & np.isfinite(cen)
            v, cen = v[ok], cen[ok]
            rhos.append(float(spearmanr(v, cen)[0]))
            q = v >= np.percentile(v, 80)
            ratio.append(float(np.median(cen[q] / v[q])))
            med.append(float(np.median(v)))
            allv.append(v)
            alln.append(v * 1024 / s.W)
        v, vn = np.concatenate(allv), np.concatenate(alln)
        r = {"sof_tag": tag,
             "spearman_within_seq": {"median": float(np.median(rhos)),
                                     "min": min(rhos), "max": max(rhos)},
             "top_quintile_sof_over_d": {"median": float(np.median(ratio)),
                                         "min": min(ratio),
                                         "max": max(ratio)},
             "median_seq_median": float(np.median(med)),
             "share_gt5": float(np.mean(v > 5)),
             "share_gt5_1024": float(np.mean(vn > 5)),
             "quintile_mean_dose": (qsum / np.maximum(qn, 1)).tolist()}
        res[ds] = r
        print(f"{ds} ({tag}): within-seq Spearman(d, SOF centre shift) "
              f"median {r['spearman_within_seq']['median']:.2f} "
              f"[{min(rhos):.2f}, {max(rhos):.2f}]; top-quintile SOF/d "
              f"median {r['top_quintile_sof_over_d']['median']:.2f}; "
              f"median seq-median d {r['median_seq_median']:.2f}; frames "
              f"d>5: {100 * r['share_gt5']:.1f}% (1024-px width: "
              f"{100 * r['share_gt5_1024']:.1f}%); quintile mean doses "
              + " ".join(f"{x:.2f}" for x in r["quintile_mean_dose"]))
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
