#!/usr/bin/env python3
"""Experiment D: mask-domain geometric transport (zero re-rendering).

Arm geo: propagate the GT mask purely by geometry -- warp mask_t to frame
t+1's viewpoint using GT relative pose + depth_t (forward warp, z-buffer).
No SAM2, no pixel re-rendering. IoU vs GT mask_{t+1}.
Compare against Exp A (SAM2 memory) and the raw ego-motion baseline
(mask frozen in pixel coords = 'naive').

If geo-arm degrades slower than SAM2-raw at high dose, geometry transport
is the right compensation operator -> method core validated.
"""
import glob
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import h5py

sys.path.insert(0, "/data/work")
from midair_inject import quat_to_R, rotvec  # noqa: E402
from exp_c_sam2_comp import warp_mask_multi  # noqa: E402


def largest(mask, min_area):
    nn, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if nn <= 1:
        return None
    i = 1 + int(np.argmax(stats[1:, 4]))
    return (lab == i).astype(np.uint8) if stats[i, 4] >= min_area else None


def main():
    expA = json.load(open("/data/work/expA_results.json"))
    order, Rc, f, dsc = "xyzw", rotvec(0, math.pi / 2, 0), 576.0, 0.1
    out = []
    for r in expA:
        if np.nanmedian(np.nan_to_num(r["ious"][-10:], nan=0)) < 0.05:
            continue
        scene, traj = r["scene"], r["traj"]
        root = (f"/data/datasets/midair/{'Kite' if scene in ('cloudy','sunny','foggy','sunset') else 'PLE'}_training/{scene}")
        colors = sorted(glob.glob(f"{root}/color_left/{traj}/*.JPEG"))
        depths = sorted(glob.glob(f"{root}/depth/{traj}/*.PNG"))
        segs = sorted(glob.glob(f"{root}/segmentation/{traj}/*.PNG"))
        h = h5py.File(f"{root}/sensor_records.hdf5", "r")
        att = np.array(h[traj]["groundtruth"]["attitude"])
        pos = np.array(h[traj]["groundtruth"]["position"])

        def pose(i):
            rec = min(4 * i, len(att) - 1)
            R = quat_to_R(att[rec], order) @ Rc.T
            t = pos[rec]
            R = R.T
            t = -R @ t
            return R, t

        n = min(len(colors), len(segs))
        eff = min(120, n)
        s0 = (n - eff) // 2
        idxs = list(range(s0, s0 + eff, 2))
        K = np.array([[f, 0, 256], [0, f, 256], [0, 0, 1]])

        init_cls = r.get("init_class", 4)
        prev = None
        gt = []
        for i in idxs:
            seg = cv2.imread(segs[i], cv2.IMREAD_UNCHANGED)
            m = (seg == init_cls).astype(np.uint8)
            nn, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
            best, bs = None, 0.0
            for k in range(1, nn):
                if stats[k, 4] < 300:
                    continue
                comp = (lab == k).astype(np.uint8)
                s = float((np.logical_and(comp, prev)).sum()) if prev is not None \
                    else float(stats[k, 4])
                if s > bs:
                    best, bs = comp, s
            gt.append(best)
            if best is not None:
                prev = best > 0
        if gt[0] is None:
            continue

        def iou(a, b):
            u = np.logical_or(a, b).sum()
            return float(np.logical_and(a, b).sum() / u) if u else float("nan")

        # arms over frames: transport GT mask from t to t+1 by geometry
        iou_geo, iou_frozen = [1.0], [1.0]
        cur = cv2.resize(gt[0], (512, 512),
                         interpolation=cv2.INTER_NEAREST).astype(np.uint8)
        frozen = cur.copy()
        for j in range(len(idxs) - 1):
            i, i2 = idxs[j], idxs[j + 1]
            dep = cv2.resize(cv2.imread(depths[i], cv2.IMREAD_UNCHANGED)
                             .astype(np.float32), (512, 512),
                             interpolation=cv2.INTER_NEAREST)
            R1, t1 = pose(i)
            R2, t2 = pose(i2)
            cur = warp_mask_multi([cur], [dep], K, [R1], [t1], R2, t2,
                                  512, 512, f, dsc, dilate=False)
            g = gt[j + 1]
            if g is not None:
                g5 = cv2.resize(g, (512, 512),
                                interpolation=cv2.INTER_NEAREST)
                iou_geo.append(iou(cur > 0, g5 > 0))
                iou_frozen.append(iou(frozen > 0, g5 > 0))
            else:
                iou_geo.append(float("nan"))
                iou_frozen.append(float("nan"))
        out.append({"scene": scene, "traj": traj, "dose": r["dose_median"],
                    "iou_sam2_raw": r["ious"][:len(iou_geo)],
                    "iou_geo": iou_geo, "iou_frozen": iou_frozen})
        print(f"{scene}/{traj}: dose {r['dose_median']:.3f}  "
              f"SAM2 {np.nanmedian(r['ious'][-10:]):.3f}  "
              f"geo {np.nanmedian(iou_geo[-10:]):.3f}  "
              f"frozen {np.nanmedian(iou_frozen[-10:]):.3f}", flush=True)
    Path("/data/work/expD_results.json").write_text(json.dumps(out, indent=1))
    print("saved /data/work/expD_results.json")


if __name__ == "__main__":
    main()
