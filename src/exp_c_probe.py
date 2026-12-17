"""Probe: where does Experiment C v2 break? mask areas + overlay."""
import glob
import json
import math
import sys

import cv2
import numpy as np
import torch
import h5py

sys.path.insert(0, "/data/work")
from midair_inject import quat_to_R, rotvec, warp_multi
from exp_c_sam2_comp import warp_mask_multi

root = "/data/datasets/midair/Kite_training/cloudy"
traj = "trajectory_3010"
order, Rc, f, dsc = "xyzw", rotvec(0, math.pi / 2, 0), 576.0, 0.1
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

def largest(mask, min_area):
    nn, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if nn <= 1:
        return None
    i = 1 + int(np.argmax(stats[1:, 4]))
    return (lab == i).astype(np.uint8) if stats[i, 4] >= min_area else None

m0 = None
for cls in (4, 5, 6, 8, 2, 3):
    m0 = largest(cv2.imread(segs[idxs[0]], cv2.IMREAD_UNCHANGED) == cls, 2000)
    if m0 is not None:
        print("init class:", cls, "area:", int(m0.sum()))
        break

CHUNK = 10
for j in (0, 1, 5, 10, 11, 20):
    i = idxs[j]
    c0 = idxs[(j // CHUNK) * CHUNK]
    Ra, ta = pose(c0)
    gt_j = largest(cv2.imread(segs[i], cv2.IMREAD_UNCHANGED) ==
                   (4 if m0 is not None else 4), 300)
    gt_j_full = gt_j if gt_j is not None else np.zeros((1024, 1024), np.uint8)
    g5 = cv2.resize(gt_j_full, (512, 512), interpolation=cv2.INTER_NEAREST)
    dep_j = cv2.resize(cv2.imread(depths[i], cv2.IMREAD_UNCHANGED)
                       .astype(np.float32), (512, 512),
                       interpolation=cv2.INTER_NEAREST)
    Rj, tj = pose(i)
    gm = warp_mask_multi([g5], [dep_j], K, [Rj], [tj], Ra, ta, 512, 512, f, dsc)
    # stabilized image
    nb = range(max(idxs[0], i - 4), min(idxs[-1], i + 4) + 1, 2)
    frames = [cv2.resize(cv2.imread(colors[k]), (512, 512)) for k in nb]
    deps = [cv2.resize(cv2.imread(depths[k], cv2.IMREAD_UNCHANGED)
            .astype(np.float32), (512, 512),
            interpolation=cv2.INTER_NEAREST) for k in nb]
    poses = [pose(k) for k in nb]
    im, cov = warp_multi(frames, deps, K, [p[0] for p in poses],
                         [p[1] for p in poses], Ra, ta, (512, 512), f, dsc)
    print(f"j={j} i={i} anchor={c0}: gt area {int(g5.sum())} -> warped "
          f"{int(gm.sum())} | img cov {cov:.2f}")
    if j in (0, 11):
        ov = im.copy()
        ov[gm > 0] = (0, 0, 255)
        cv2.imwrite(f"/tmp/expc_probe_j{j}.jpg", ov)
        print("saved overlay /tmp/expc_probe_j%d.jpg" % j)
