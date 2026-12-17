#!/usr/bin/env python3
"""Experiment E1 v2: static-gated vs full-frame ego estimation on Mid-Air.

v2 fixes (2026-12-14):
  * descriptors computed with the mask passed natively to
    detectAndCompute -- v1 filtered keypoints manually and recomputed
    descriptors with sift.compute(), which can drop keypoints and
    desynchronize the keypoint/descriptor lists (the ~20x inlier
    collapse);
  * findEssentialMat guarded (v1 crashed on degenerate configs, e.g.\
    the fall scene);
  * self-contained: pairs and dose come from the dataset and its
    sensor_records directly (v1 read the outdated expA_results.json);
  * four arms implementing the M1 partition with the verified class
    table (id: 1 animals, 2 trees, 3 dirt ground, 4 ground vegetation,
    5 rocky ground, 6 boulders, 8 water plane, 9 construction, 10 road,
    11 train track, 12 road sign, 13 other man-made; 0 unlabelled):
      full       : no mask
      no_dyn     : exclude class 1 (animals)          (~ full on Mid-Air)
      no_nonrigid: exclude 1,2,4,8  (M1: dynamic + non-rigid)
      rigid_only : keep 3,5,6,9,10,11,12,13 only (strict static union)

Metric: rotation error vs GT relative rotation (deg) and inlier counts,
per pair; dose = |GT angular velocity| over the pair window.
"""
import argparse
import glob
import json
import math
import sys
from pathlib import Path

import cv2
import h5py
import numpy as np

sys.path.insert(0, "/data/work")
from midair_inject import quat_to_R, rotvec  # noqa: E402

F = 576.0
K = np.array([[F, 0, 512], [0, F, 512], [0, 0, 1]], dtype=np.float64)
RIGID = (3, 5, 6, 9, 10, 11, 12, 13)
NONRIGID = (1, 2, 4, 8)
ARMS = ("full", "no_dyn", "no_nonrigid", "rigid_only")
TAU = 1.5
STEP = 2          # frames between pair members
STRIDE = 4        # stride between pairs
WINDOW = 120      # frames analysed per clip (centred)
FALLS = {"Kite_training": ("cloudy", "foggy", "sunny", "sunset"),
         "PLE_training": ("fall", "spring", "winter")}


def rot_angle(R):
    return math.degrees(math.acos(max(-1.0, min(1.0,
            (np.trace(R) - 1) / 2))))


def make_mask(seg, arm):
    if arm == "full":
        return None
    seg = seg[..., 0] if seg.ndim == 3 else seg
    if arm == "no_dyn":
        m = ~np.isin(seg, (1,))
    elif arm == "no_nonrigid":
        m = ~np.isin(seg, NONRIGID)
    else:
        m = np.isin(seg, RIGID)
    return m.astype(np.uint8)


def estimate_R(img1, img2, mask1, seg1, arm):
    g1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create(nfeatures=8000)
    k1, d1 = sift.detectAndCompute(g1, make_mask(seg1, arm))
    k2, d2 = sift.detectAndCompute(g2, None)
    if d1 is None or d2 is None or len(k1) < 8 or len(k2) < 8:
        return None, 0
    good = []
    for kn in cv2.BFMatcher().knnMatch(d1, d2, k=2):
        if len(kn) < 2:                     # newer cv2 returns flat lists
            continue
        a, b = kn[0], kn[1]
        if b is not None and a.distance < 0.75 * b.distance:
            good.append(a)
    if len(good) < 8:
        return None, len(good)
    p1 = np.float32([k1[g.queryIdx].pt for g in good])
    p2 = np.float32([k2[g.trainIdx].pt for g in good])
    try:
        E, inl = cv2.findEssentialMat(p1, p2, K, method=cv2.RANSAC,
                                      prob=0.999, threshold=TAU)
    except cv2.error:
        return None, len(good)
    if E is None or E.shape != (3, 3):
        return None, len(good)
    sel = inl.ravel() > 0
    if sel.sum() < 8:
        return None, int(sel.sum())
    _, R, _, _ = cv2.recoverPose(E, p1[sel], p2[sel], K)
    return R, int(sel.sum())


def clip(root, scene, traj):
    colors = sorted(glob.glob(f"{root}/color_left/{traj}/*.JPEG"))
    segs = sorted(glob.glob(f"{root}/segmentation/{traj}/*.PNG"))
    if not colors or not segs:
        print(f"[{scene}/{traj}] missing modality "
              f"(color {len(colors)}, seg {len(segs)}); skip", flush=True)
        return None
    n = min(len(colors), len(segs))
    if n < 2 * STEP + STRIDE:
        return None
    with h5py.File(f"{root}/sensor_records.hdf5", "r") as h:
        att = np.array(h[traj]["groundtruth"]["attitude"])
        ang = np.array(h[traj]["groundtruth"]["angular_velocity"])
    eff = min(WINDOW, n)
    s0 = (n - eff) // 2
    order, Rc = "xyzw", rotvec(0, math.pi / 2, 0)

    def pose(i):
        rec = min(4 * i, len(att) - 1)
        return (quat_to_R(att[rec], order) @ Rc.T).T

    res = {"scene": scene, "traj": traj, "n_pairs": 0, "arms": {},
           "dose": []}
    for arm in ARMS:
        res["arms"][arm] = {"err": [], "inl": []}
    for i in range(s0, s0 + eff - STEP, STRIDE):
        j = i + STEP
        img1 = cv2.imread(colors[i])
        img2 = cv2.imread(colors[j])
        seg1 = cv2.imread(segs[i], cv2.IMREAD_UNCHANGED)
        if img1 is None or img2 is None or seg1 is None:
            continue
        r0, r1 = min(4 * i, len(ang) - 1), min(4 * j, len(ang) - 1)
        dose = float(np.abs(ang[r0:r1 + 1]).mean())
        Rgt = pose(j) @ pose(i).T
        if rot_angle(Rgt) < 0.01:
            continue
        res["dose"].append(dose)
        for arm in ARMS:
            R, n_inl = estimate_R(img1, img2, None, seg1, arm)
            if R is not None:
                res["arms"][arm]["err"].append(rot_angle(R @ Rgt.T))
                res["arms"][arm]["inl"].append(n_inl)
        res["n_pairs"] += 1
    if not res["n_pairs"]:
        return None
    seg0 = cv2.imread(segs[s0], cv2.IMREAD_UNCHANGED)
    if seg0 is not None:
        seg0 = seg0[..., 0] if seg0.ndim == 3 else seg0
        res["coverage"] = {arm: float(make_mask(seg0, arm).mean())
                           for arm in ARMS if arm != "full"}
        res["coverage"]["full"] = 1.0
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/data/datasets/midair")
    ap.add_argument("--out", default="/data/work/expE1v2_results.json")
    args = ap.parse_args()
    out = []
    for fam, scenes in FALLS.items():
        for scene in scenes:
            root = f"{args.root}/{fam}/{scene}"
            trajs = sorted(glob.glob(f"{root}/color_left/trajectory_*"))
            if not trajs:
                print(f"[{fam}/{scene}] no trajectories; skip", flush=True)
                continue
            for tp in trajs:
                traj = tp.split("/")[-1]
                r = clip(root, scene, traj)
                if r is None:
                    continue
                out.append(r)
                line = (f"[{scene}/{traj}] dose med "
                        f"{np.median(r['dose']):.3f} rad/s  n={r['n_pairs']}"
                        + "".join(
                    f"  {a} {np.median(r['arms'][a]['err']):.2f}deg"
                    f"/inl {np.mean(r['arms'][a]['inl']):.0f}"
                    if r["arms"][a]["err"] else
                    f"  {a} n/a" for a in ARMS))
                print(line, flush=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print("saved", args.out)


if __name__ == "__main__":
    main()
