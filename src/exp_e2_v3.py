#!/usr/bin/env python3
"""E2 v3: dynamic-gating with OUR VisDrone detector (best.pt) as mask source.

Arms: full-frame SIFT+E-RANSAC vs detector-gated (exclude detected
person/car/bicycle/van/truck/tricycle/bus/motor boxes, dilated).
Also ranks sequences by detector-dynamic ratio (output for selecting
high-dynamic battleground sequences).
"""
import argparse
import glob
import json
import math
import os

import cv2
import numpy as np

SZ = 640
F_EST = 0.7
DYN_CLS = {0, 1, 2, 3, 5, 6, 7, 8, 9}   # all VisDrone classes are dynamic-capable


def rot_angle(R):
    return math.degrees(math.acos(max(-1, min(1, (np.trace(R) - 1) / 2))))


def estimate_R(img1, img2, K, mask1=None):
    g1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create(nfeatures=10000)
    k1, d1 = sift.detectAndCompute(g1, None)
    if mask1 is not None:
        keep = [i for i, k in enumerate(k1)
                if mask1[int(k.pt[1]), int(k.pt[0])] == 0]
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
    try:
        E, inl = cv2.findEssentialMat(p1, p2, K, method=cv2.RANSAC,
                                      prob=0.999, threshold=1.5)
    except cv2.error:
        return None, len(good)
    if E is None or E.shape != (3, 3):
        return None, len(good)
    _, R, t, _ = cv2.recoverPose(E, p1[inl.ravel() > 0],
                                 p2[inl.ravel() > 0], K)
    return R, int(inl.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq-root", required=True)
    ap.add_argument("--poses", required=True)
    ap.add_argument("--model", default="/data/work/runs/baseline/weights/best.pt")
    ap.add_argument("--out", default="/data/work/expE2_results_v3.json")
    ap.add_argument("--pairs", type=int, default=20)
    args = ap.parse_args()

    from ultralytics import YOLO
    yolo = YOLO(args.model)
    gt = json.load(open(args.poses))
    gtmap = {os.path.basename(v["file"]): (np.array(v["R"]), np.array(v["t"]))
             for v in gt["views"]}
    K = np.array([[F_EST * SZ, 0, SZ / 2], [0, F_EST * SZ, SZ / 2],
                  [0, 0, 1]], np.float64)

    res = []
    for seq in sorted(d for d in glob.glob(f"{args.seq_root}/*")
                      if os.path.isdir(d)):
        name = os.path.basename(seq)
        # multi-sequence pose files key views as "<seq>/<frame>.jpg";
        # single-sequence files key by frame name only.  Support both.
        sub = {os.path.basename(v["file"]): (np.array(v["R"]), np.array(v["t"]))
               for v in gt["views"]
               if os.path.basename(os.path.dirname(v["file"])) == name}
        if sub:
            localmap = sub
        else:
            localmap = gtmap
        frames = sorted(sub.keys()) if sub else sorted(
            set(os.path.basename(v["file"]) for v in gt["views"]))
        if len(frames) < 6:
            continue
        ef, eg, dr = [], [], []
        for a, b in list(zip(frames[::2], frames[2::2]))[:args.pairs]:
            i1 = cv2.resize(cv2.imread(os.path.join(seq, a)), (SZ, SZ))
            i2 = cv2.resize(cv2.imread(os.path.join(seq, b)), (SZ, SZ))
            det = yolo.predict(i1, verbose=False, conf=0.25, imgsz=640)[0]
            m1 = np.zeros((SZ, SZ), np.uint8)
            ndyn = 0
            for box, cls in zip(det.boxes.xyxy.cpu().numpy(),
                                det.boxes.cls.cpu().numpy().astype(int)):
                if cls in DYN_CLS:
                    ndyn += 1
                    x0, y0, x1, y1 = box
                    cv2.rectangle(m1, (int(x0-6), int(y0-6)),
                                  (int(x1+6), int(y1+6)), 1, -1)
            dr.append(float(m1.mean()))
            Rf, nf = estimate_R(i1, i2, K, None)
            Rg, ng = estimate_R(i1, i2, K, m1)
            if a in localmap and b in localmap:
                Ra, _ = localmap[a]; Rb, _ = localmap[b]
                Rgt = Rb @ Ra.T
                if Rf is not None:
                    ef.append(rot_angle(Rf @ Rgt.T))
                if Rg is not None:
                    eg.append(rot_angle(Rg @ Rgt.T))
        if ef and eg:
            res.append({"seq": name, "dyn_ratio": float(np.mean(dr)),
                        "err_full": ef, "err_gated": eg})
            print(f"{name}: dyn {np.mean(dr):.3f}  full "
                  f"{np.median(ef):.2f} deg  det-gated "
                  f"{np.median(eg):.2f} deg", flush=True)
    json.dump(res, open(args.out, "w"), indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()
