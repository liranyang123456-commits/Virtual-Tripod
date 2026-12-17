#!/usr/bin/env python3
"""Does the pose-free dose follow the camera's rotation?

Compares, on VisDrone test-dev, the phase-correlation dose (bench_prep
dose cache, px/frame) with the relative rotation between consecutive VGGT
views (corrected v2 poses; views are every 2nd frame, so a view pair spans
two frame steps). For a pair of frames (f, f+2) the image displacement is
the vector sum u_{f+1} + u_{f+2}; its magnitude is compared with the VGGT
rotation angle of the pair. Reports per-sequence Spearman rho and the
pooled rho of within-sequence ranks.

  python dose_validity.py --poses /data/ego_uav/poses_all_v2 --out dv.json
"""
import argparse
import json
import math
import os

import numpy as np
from scipy.stats import spearmanr

import bench_data
from bench_prep import cache_dir


def angle(R):
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--poses", required=True)
    ap.add_argument("--split", default="test-dev")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res, pooled_r, pooled_d = {}, [], []
    for s in bench_data.load("visdrone", a.split):
        p = f"{a.poses}/{s.name}_poses.json"
        if not os.path.exists(p):
            continue
        views = json.load(open(p))["views"]
        idx = [int(os.path.splitext(os.path.basename(v["file"]))[0]) - 1
               for v in views]
        z = np.load(cache_dir("visdrone", a.split) / "dose" / f"{s.name}.npz")
        vx, vy = np.nan_to_num(z["vx"]), np.nan_to_num(z["vy"])
        rot, disp, trans = [], [], []
        for (i0, v0), (i1, v1) in zip(zip(idx, views), zip(idx[1:], views[1:])):
            R0, R1 = np.array(v0["R"]), np.array(v1["R"])
            R = R1 @ R0.T
            # camera centres (w2c: C = -R^T t); VGGT scale is fixed per
            # sequence, so within-sequence ranks of |dC| are meaningful
            C0 = -R0.T @ np.array(v0["t"])
            C1 = -R1.T @ np.array(v1["t"])
            u = np.array([vx[i0 + 1:i1 + 1].sum(), vy[i0 + 1:i1 + 1].sum()])
            rot.append(angle(R))
            trans.append(float(np.linalg.norm(C1 - C0)))
            disp.append(float(np.hypot(*u)))
        rot, disp, trans = np.array(rot), np.array(disp), np.array(trans)
        rho, pv = spearmanr(rot, disp)
        rho_t, pv_t = spearmanr(trans, disp)
        res[s.name] = {"n_pairs": len(rot), "rho": float(rho), "p": float(pv),
                       "rho_trans": float(rho_t), "p_trans": float(pv_t),
                       "median_rot_deg": float(np.median(rot)),
                       "median_disp_px": float(np.median(disp))}
        print(f"  translation: rho {rho_t:+.2f} (p {pv_t:.1e})")
        rk = lambda x: (np.argsort(np.argsort(x)) + 0.5) / len(x)
        pooled_r += list(rk(rot))
        pooled_d += list(rk(disp))
        print(f"{s.name}: {len(rot)} pairs, rho {rho:+.2f} (p {pv:.1e}); "
              f"median rotation {np.median(rot):.2f} deg, displacement "
              f"{np.median(disp):.1f} px", flush=True)
    rho, pv = spearmanr(pooled_r, pooled_d)
    rhos = [r["rho"] for r in res.values()]
    print("median per-sequence rho with translation:",
          round(float(np.median([r["rho_trans"] for r in res.values()])), 2))
    seq_rot = [r["median_rot_deg"] for r in res.values()]
    seq_disp = [r["median_disp_px"] for r in res.values()]
    rs, ps = spearmanr(seq_rot, seq_disp)
    out = {"per_seq": res, "pooled_within_rank_rho": float(rho),
           "pooled_p": float(pv),
           "median_seq_rho": float(np.median(rhos)),
           "seq_level_rho": float(rs), "seq_level_p": float(ps)}
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"pooled within-sequence rank rho {rho:.2f} (p {pv:.1e}); median "
          f"per-sequence rho {np.median(rhos):.2f}; sequence-level rho "
          f"{rs:.2f} (p {ps:.3f}), n = {len(res)}")


if __name__ == "__main__":
    main()
