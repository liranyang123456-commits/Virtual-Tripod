#!/usr/bin/env python3
"""Warp variants that isolate BoxMOT's state-transform code path.

BoxMOT warps track states with a closed-form similarity update when the
CMC matrix passes `is_orientation_preserving_similarity` (exact equality
of the similarity coefficients up to ~1e-14), and otherwise with a generic
finite-difference transform of box corners. A warp with a 1e-6 relative
anisotropy is geometrically the same (1e-3 px over 1000 px) but takes the
generic path. Variants written next to the source arm in the CMC cache:

  <arm>_sim : projection onto the nearest similarity
              [[a, -b, tx], [b, a, ty]], a = (a00 + a11)/2, b = (a10 - a01)/2
  <arm>_eps : the same matrix with a00 multiplied by (1 + 1e-6)

  python bench_warp_variants.py --dataset uavdt --split test \
      --det-tag v11l_1024 --arms sof,pc
"""
import argparse

import numpy as np

import bench_data
from bench_prep import cache_dir


def to_sim(W):
    W = W.copy()
    a = (W[:, 0, 0] + W[:, 1, 1]) / 2
    b = (W[:, 1, 0] - W[:, 0, 1]) / 2
    W[:, 0, 0], W[:, 1, 1] = a, a
    W[:, 0, 1], W[:, 1, 0] = -b, b
    W[:, 2] = (0.0, 0.0, 1.0)
    return W


def to_eps(W):
    W = W.copy()
    W[:, 0, 0] *= 1 + 1e-6
    return W


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--det-tag", required=True)
    ap.add_argument("--arms", default="sof,pc")
    ap.add_argument("--kinds", default="sim,eps")
    a = ap.parse_args()
    from boxmot.trackers.common.motion.cmc.state import \
        is_orientation_preserving_similarity as is_sim
    root = cache_dir(a.dataset, a.split) / "cmc" / a.det_tag
    names = [s.name for s in bench_data.load(a.dataset, a.split)]
    for arm in a.arms.split(","):
        for kind in a.kinds.split(","):
            out = root / f"{arm}_{kind}"
            out.mkdir(parents=True, exist_ok=True)
            n = ok = 0
            for name in names:
                W = np.load(root / arm / f"{name}.npy")
                if np.abs(W[:, 2] - (0, 0, 1)).max() > 1e-9:
                    raise SystemExit(f"{arm}/{name}: projective warp, "
                                     f"no similarity variant")
                V = to_sim(W) if kind == "sim" else to_eps(W)
                np.save(out / f"{name}.npy", V)
                for H in V:
                    n += 1
                    ok += is_sim(H[:2, :3].astype(np.float32))
            print(f"{out.name}: {len(names)} sequences, {n} frames, "
                  f"{100 * ok / n:.1f}% pass the similarity test")


if __name__ == "__main__":
    main()
