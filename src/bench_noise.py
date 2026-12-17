#!/usr/bin/env python3
"""Pose-noise arms (ablation A4): perturb a cached CMC warp sequence by a
random rotation about the image centre, eps_t ~ N(0, sigma^2) per frame.

Nested design: one standard-normal draw z_t per (sequence, frame) is shared
by every sigma (eps_t = sigma * z_t), so arms differ only in scale.

  python3 bench_noise.py --dataset visdrone --split val --det-tag v8n_1024 \
      --base sof --sigmas 0.05,0.1,0.25,0.5,1,2,4
writes cmc/<det_tag>/<base>_n<sigma>/<seq>.npy
"""
import argparse
import zlib

import numpy as np

import bench_data
from bench_prep import cache_dir


def rot_about(W, H, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    cx, cy = W / 2, H / 2
    T1 = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1.0]])
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    T2 = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1.0]])
    return T2 @ R @ T1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--det-tag", required=True)
    ap.add_argument("--base", default="sof")
    ap.add_argument("--sigmas", default="0.05,0.1,0.25,0.5,1,2,4")
    a = ap.parse_args()
    root = cache_dir(a.dataset, a.split) / "cmc" / a.det_tag
    for s in bench_data.load(a.dataset, a.split):
        base = np.load(root / a.base / f"{s.name}.npy")
        rng = np.random.default_rng(zlib.crc32(s.name.encode()))
        z = rng.standard_normal(len(base))
        z[0] = 0.0                                   # frame 0: identity
        for sg in a.sigmas.split(","):
            sig = float(sg)
            out = np.stack([rot_about(s.W, s.H, sig * z[t]) @ base[t]
                            for t in range(len(base))])
            p = root / f"{a.base}_n{sg}" / f"{s.name}.npy"
            p.parent.mkdir(parents=True, exist_ok=True)
            np.save(p, out)
        print(s.name, len(base), "frames; |z| mean", round(float(
            np.abs(z[1:]).mean()), 3), flush=True)


if __name__ == "__main__":
    main()
