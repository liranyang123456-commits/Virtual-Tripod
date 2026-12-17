#!/usr/bin/env python3
"""E2: full-frame vs static-gated ego estimation on VisDrone, against
VGGT pseudo-GT poses. Three arms:
  full   : SIFT+E-RANSAC over the whole frame
  gated  : keypoints restricted to static-mask (255) pixels
  gated+ : static pixels + dynamic-capable excluded (same as gated here)
Reports per-sequence rotation error vs pseudo-GT, inlier counts, and the
dynamic-ratio of each sequence (for the E3 contamination preview).
"""
import argparse
import glob
import json
import math
import os

import cv2
import numpy as np

F_EST = 0.7          # focal ratio guess for 640px frames -> f=448
SZ = 640


def rot_angle(R):
    return math.degrees(math.acos(max(-1, min(1, (np.trace(R) - 1) / 2))))


def estimate_R(img1, img2, K, mask1=None):
    g1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create(nfeatures=10000)
    k1, d1 = sift.detectAndCompute(g1, None)
    if mask1 is not None:
        keep = [i for i, k in enumerate(k1)
                if mask1[int(k.pt[1]), int(k.pt[0])] == 255]
        k1 = [k1[i] for i in keep]
        d1 = d1[keep] if d1 is not None and len(keep) else None
    k2, d2 = sift.detectAndCompute(g2, None)
    if d1 is None or len(k1) < 10 or d2 is None:
        return None, 0
    bf = cv2.BFMatcher()
    m = bf.knnMatch(d1, d2, k=2)
    good = [a for a, b in m if a.distance < 0.75 * b.distance]
    if len(good) < 10:
        return None, len(good)
    p1 = np.float32([k1[g.queryIdx].pt for g in good])
    p2 = np.float32([k2[g.trainIdx].pt for g in good])
    E, inl = cv2.findEssentialMat(p1, p2, K, method=cv2.RANSAC,
                                  prob=0.999, threshold=1.5)
    if E is None or E.shape != (3, 3):
        return None, len(good)
    _, R, t, _ = cv2.recoverPose(E, p1[inl.ravel() > 0],
                                 p2[inl.ravel() > 0], K)
    return R, int(inl.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq-root", required=True,
                    help="dir of sequence dirs (images)")
    ap.add_argument("--masks-root", required=True)
    ap.add_argument("--poses", required=True, help="VGGT poses json")
    ap.add_argument("--out", default="/data/work/expE2_results.json")
    ap.add_argument("--pairs", type=int, default=20)
    args = ap.parse_args()

    gt = json.load(open(args.poses))
    views = gt["views"]
    # map filename -> (R,t) at estimation resolution
    gtmap = {}
    for v in views:
        R = np.array(v["R"]); t = np.array(v["t"])
        gtmap[os.path.basename(v["file"])] = (R, t)
    K = np.array([[F_EST * SZ, 0, SZ / 2], [0, F_EST * SZ, SZ / 2],
                  [0, 0, 1]], np.float64)

    res = []
    seqs = sorted([d for d in glob.glob(f"{args.seq_root}/*")
                   if os.path.isdir(d)])
    for seq in seqs:
        name = os.path.basename(seq)
        masks_dir = os.path.join(args.masks_root, name)
        if not os.path.isdir(masks_dir):
            continue
        frames = sorted(set(os.path.basename(v["file"]) for v in views
                            if os.path.basename(
                                os.path.dirname(v["file"])) == name))
        frames = [f for f in frames if os.path.exists(
            os.path.join(masks_dir, f + ".png"))]
        if len(frames) < 6:
            continue
        ef, eg, if_, ig_, dr = [], [], [], [], []
        for a, b in list(zip(frames[::2], frames[2::2]))[:args.pairs]:
            i1 = cv2.resize(cv2.imread(os.path.join(seq, a)), (SZ, SZ))
            i2 = cv2.resize(cv2.imread(os.path.join(seq, b)), (SZ, SZ))
            m1 = cv2.imread(os.path.join(masks_dir, a + ".png"),
                            cv2.IMREAD_UNCHANGED)
            m1r = cv2.resize(m1, (SZ, SZ), interpolation=cv2.INTER_NEAREST)
            dr.append(float((m1 == 128).mean()))
            Rf, nf = estimate_R(i1, i2, K, None)
            Rg, ng = estimate_R(i1, i2, K, m1r)
            if a in gtmap and b in gtmap:
                Ra, ta_ = gtmap[a]; Rb, tb = gtmap[b]
                Rgt = Rb @ Ra.T
                if Rf is not None:
                    ef.append(rot_angle(Rf @ Rgt.T)); if_.append(nf)
                if Rg is not None:
                    eg.append(rot_angle(Rg @ Rgt.T)); ig_.append(ng)
        if ef and eg:
            res.append({"seq": name, "dyn_ratio": float(np.mean(dr)),
                        "err_full": ef, "err_gated": eg,
                        "inl_full": if_, "inl_gated": ig_})
            print(f"{name}: dyn {np.mean(dr):.2f}  full "
                  f"{np.median(ef):.2f} deg (inl {np.mean(if_):.0f})  "
                  f"gated {np.median(eg):.2f} deg (inl {np.mean(ig_):.0f})",
                  flush=True)
    json.dump(res, open(args.out, "w"), indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()
