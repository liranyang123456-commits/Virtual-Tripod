#!/usr/bin/env python3
"""Probe: is the FIXED siftH warp actually correct?

For the first N informative frames of one sequence, print the
independent phase-correlation translation (vpc), the siftH warp's centre
shift (full coords), the raw small-image homography translation, and the
inlier count.  If the conjugation fix works, |centre_shift - vpc| should
be small on most frames.
"""
import glob
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, "/data/work")
from exp_e5_mot_v2 import detect_all, load_gt, phase_dose, vr  # noqa
from exp_e5b_ladder import est_warps, centre_shift  # noqa


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "uav0000117_02622_v"
    split = "val"
    root = vr(split)
    paths = sorted(glob.glob(f"{root}/sequences/{name}/*.jpg"))[:200]
    with ThreadPoolExecutor(16) as ex:
        frames = list(ex.map(cv2.imread, paths))
    Hh, W = frames[0].shape[:2]
    sw, sh = 256, max(1, round(Hh * 256 / W))
    with ThreadPoolExecutor(16) as ex:
        small = list(ex.map(
            lambda im: cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY),
                                  (sw, sh), interpolation=cv2.INTER_AREA
                                  ).astype(np.float32), frames))
    dets = detect_all(frames, Path("/data/work/e5_cache_val") / f"{name}.pkl")
    vx, vy, rp = phase_dose(small, W)
    out, ninl, rej = est_warps(frames, dets, W, Hh, vx, vy, rp)
    Hs = out["siftH"]
    print(f"seq={name} W={W} Hh={Hh}  rejected={rej}")
    print(f"{'k':>4s} {'vpc':>12s} {'siftH_shift':>12s} {'|diff|':>7s} "
          f"{'inl':>5s} {'resp':>5s}")
    shown = 0
    for k in range(1, len(frames)):
        v = np.hypot(vx[k], vy[k])
        if not np.isfinite(v) or v <= 1.0 or rp[k] < 0.2:
            continue
        cs = centre_shift(Hs[k], W, Hh)
        d = float(np.hypot(*(cs - np.array([vx[k], vy[k]]))))
        print(f"{k:4d} ({vx[k]:+5.1f},{vy[k]:+5.1f}) "
              f"({cs[0]:+5.1f},{cs[1]:+5.1f}) {d:7.2f} "
              f"{ninl[k] if k < len(ninl) else -1:5d} {rp[k]:5.2f}")
        shown += 1
        if shown >= 25:
            break
    diffs = []
    for k in range(1, len(frames)):
        if np.isfinite(vx[k]) and np.hypot(vx[k], vy[k]) > 1 and rp[k] >= 0.2:
            cs = centre_shift(Hs[k], W, Hh)
            diffs.append(float(np.hypot(*(cs - np.array([vx[k], vy[k]])))))
    print(f"informative frames: {len(diffs)}  median|diff|="
          f"{np.median(diffs):.2f}px  mean={np.mean(diffs):.2f}px")


if __name__ == "__main__":
    main()
