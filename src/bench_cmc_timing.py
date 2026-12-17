#!/usr/bin/env python3
"""Per-frame cost of every CMC arm, single CPU thread.

Times the same code paths that produced the CMC caches (bench_prep.py):
BoxMOT's SOF/ECC/ORB/SIFT modules (`apply` per frame, detector mask),
phase correlation on 256-px grayscale frames, and the gated-SIFT match set
with its three model fits. Frames are decoded before timing; reported is
the mean wall time per frame over the first --frames frames of each
sequence (median over sequences).

  OMP_NUM_THREADS=1 python bench_cmc_timing.py --dataset visdrone \
      --split test-dev --det-tag v11l_1280 --out cmc_timing.json
"""
import argparse
import json
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import cv2
import numpy as np

import bench_data
import bench_prep as P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--det-tag", required=True)
    ap.add_argument("--seqs", type=int, default=4)
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cv2.setNumThreads(1)
    seqs = bench_data.load(a.dataset, a.split)
    step = max(1, len(seqs) // a.seqs)
    seqs = seqs[::step][:a.seqs]
    res = {"threads": 1, "frames_per_seq": a.frames, "seqs": {}}
    for s in seqs:
        frames = [cv2.imread(f) for f in s.frames[:a.frames]]
        dets = P.load_dets(P.cache_dir(a.dataset, a.split) / "det" /
                           a.det_tag / f"{s.name}.npz")[:len(frames)]
        n = len(frames)
        r = {"W": s.W, "H": s.H, "n": n}
        for m in ("sof", "ecc", "orb", "sift"):
            t0 = time.perf_counter()
            P.warps_boxmot(m, frames, dets, s)
            r[m] = 1000 * (time.perf_counter() - t0) / n
        t0 = time.perf_counter()
        vx, vy, rp = P.phase_dose(frames, s.W, s.H)
        r["pc"] = 1000 * (time.perf_counter() - t0) / n
        t0 = time.perf_counter()
        P.warps_sift(frames, dets, s.W, s.H, vx, vy, rp)
        r["sift_gated_all3"] = 1000 * (time.perf_counter() - t0) / n
        res["seqs"][s.name] = r
        print(s.name, {k: (round(v, 1) if isinstance(v, float) else v)
                       for k, v in r.items()}, flush=True)
    keys = ("sof", "ecc", "orb", "sift", "pc", "sift_gated_all3")
    res["median_ms_per_frame"] = {
        k: float(np.median([r[k] for r in res["seqs"].values()]))
        for k in keys}
    json.dump(res, open(a.out, "w"), indent=1)
    print("median ms/frame:", {k: round(v, 1) for k, v in
                               res["median_ms_per_frame"].items()})


if __name__ == "__main__":
    main()
