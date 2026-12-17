#!/usr/bin/env python3
"""Jitter analysis for the E5b arms: why does the temporally-integrated
SOF (192 px) beat accurate per-frame estimators?

For each arm, the per-seq result files store the warp's centre shift per
frame (sof field, cols 2:4).  On informative frames (phase-correlation
speed > 1 px, response >= 0.2) we compute:
  dev    : mean |shift - vpc|            (accuracy vs independent truth)
  jitter : mean |shift_k - shift_{k-1} - (vpc_k - vpc_{k-1})|
           (temporal roughness beyond the true acceleration)
Prediction: siftH/affine/siftH_raw have dev ~ sof192 but jitter >> sof192.
"""
import glob
import json
import sys

import numpy as np

DIR = sys.argv[1] if len(sys.argv) > 1 else "/data/work/e5b_v3"
ARMS = sys.argv[2].split(",") if len(sys.argv) > 2 else \
    ["off", "pc256", "sof192", "sof640", "orb", "sift", "ecc", "siftH",
     "siftE"]


def main():
    per_arm = {a: {"dev": [], "jit": []} for a in ARMS}
    for f in sorted(glob.glob(f"{DIR}/*.json")):
        r = json.load(open(f))
        vx = np.array(r["dose"]["vx"], float)
        vy = np.array(r["dose"]["vy"], float)
        rp = np.array(r["dose"]["resp"], float)
        vpc = np.stack([vx, vy], 1)
        n = len(vx)
        good = np.isfinite(vx) & (np.hypot(vx, vy) > 1.0) & (rp >= 0.2)
        for a in ARMS:
            sof = np.array(r["arms"][a]["sof"], float)   # (n,4): |v|,dx,dy,0
            if sof.ndim != 2 or sof.shape[0] < 3:
                continue
            sh = sof[:, 1:3]
            m = good[:len(sh)]
            if m.sum() < 10:
                continue
            d = np.linalg.norm(sh[m] - vpc[:len(sh)][m], axis=1)
            per_arm[a]["dev"].extend(d.tolist())
            # temporal roughness: second difference minus true acceleration
            dv = sh[1:] - sh[:-1]
            tv = vpc[1:len(sh)] - vpc[:len(sh) - 1]
            mm = m[1:] & m[:-1]
            jit = np.linalg.norm(dv[mm] - tv[mm], axis=1)
            per_arm[a]["jit"].extend(jit.tolist())
    print(f"{'arm':8s} {'dev_px':>7s} {'jitter_px':>9s}  (medians over "
          "informative frames, pooled)")
    for a in ARMS:
        dev = per_arm[a]["dev"]
        jit = per_arm[a]["jit"]
        if dev:
            print(f"{a:8s} {np.median(dev):7.2f} {np.median(jit):9.2f}")
        else:
            print(f"{a:8s} {'-':>7s} {'-':>9s}")


if __name__ == "__main__":
    main()
