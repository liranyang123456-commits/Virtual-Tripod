#!/usr/bin/env python3
"""E3: contamination curve (clean rewrite). See v1 docstring.

Fixes: correct c2w->w2c conversion in GT pose; clean paste layout;
detector arm falls back to full-frame mask when no detections.
"""
import argparse
import glob
import json
import math
import sys
from itertools import cycle
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, "/data/work")
from exp_e2_v3 import estimate_R, rot_angle  # noqa: E402
from midair_inject import quat_to_R, rotvec  # noqa: E402

SZ = 640
F_EST = 0.7


def load_patches(yolo, n_want=40):
    root = ("/data/datasets/visdrone-vid/VisDrone2019-VID-val/"
            "VisDrone2019-VID-val/sequences")
    patches = []
    seqs = sorted(glob.glob(f"{root}/*"))[:3]
    for seq in seqs:
        for f in sorted(glob.glob(f"{seq}/*.jpg"))[::40]:
            im = cv2.imread(f)
            det = yolo.predict(im, verbose=False, conf=0.3, imgsz=1280)[0]
            for box in det.boxes.xyxy.cpu().numpy():
                x0, y0, x1, y1 = map(int, box)
                w, h = x1 - x0, y1 - y0
                if w < 40 or h < 40 or w * h > 200 * 200:
                    continue
                patches.append(im[y0:y1, x0:x1].copy())
                if len(patches) >= n_want:
                    return patches
    return patches


def make_layout(patches, ratio, rng):
    fa = SZ * SZ
    want = int(fa * ratio)
    layout, total = [], 0
    for p in patches:
        if total >= want:
            break
        s = 0.9 + 0.6 * rng.random()
        pw, ph = int(p.shape[1] * s), int(p.shape[0] * s)
        if pw < 12 or ph < 12 or pw >= SZ or ph >= SZ:
            continue
        layout.append((int(rng.uniform(0, SZ - pw)),
                       int(rng.uniform(0, SZ - ph)),
                       rng.uniform(-10, 10), rng.uniform(-5, 5), pw, ph))
        total += pw * ph
    return layout


def paste(frame, patches, layout, t):
    out = frame.copy()
    boxes = []
    W, H = out.shape[1], out.shape[0]
    for (x0, y0, vx, vy, pw, ph), p in zip(layout, cycle(patches)):
        x = int(x0 + vx * t) % max(1, W - pw)
        y = int(y0 + vy * t) % max(1, H - ph)
        out[y:y + ph, x:x + pw] = cv2.resize(p, (pw, ph))
        boxes.append((x, y, x + pw, y + ph))
    return out, boxes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/data/datasets/midair/Kite_training/sunny")
    ap.add_argument("--traj", default="trajectory_0000")
    ap.add_argument("--out", default="/data/work/expE3_results.json")
    ap.add_argument("--ratios", default="0,0.10,0.20,0.30,0.40,0.50")
    ap.add_argument("--pairs", type=int, default=10)
    args = ap.parse_args()

    import h5py
    order, Rc = "xyzw", rotvec(0, math.pi / 2, 0)
    colors = sorted(glob.glob(f"{args.root}/color_left/{args.traj}/*.JPEG"))
    h = h5py.File(f"{args.root}/sensor_records.hdf5", "r")
    att = np.array(h[args.traj]["groundtruth"]["attitude"])

    def pose_w2c(i):
        rec = min(4 * i, len(att) - 1)
        return (quat_to_R(att[rec], order) @ Rc.T).T

    from ultralytics import YOLO
    yolo = YOLO("/data/work/runs/baseline/weights/best.pt")
    patches = load_patches(yolo)
    print(f"{len(patches)} patches", flush=True)
    K = np.array([[F_EST * SZ, 0, SZ / 2], [0, F_EST * SZ, SZ / 2],
                  [0, 0, 1]], np.float64)
    s0 = len(colors) // 3
    idxs = list(range(s0, s0 + 2 * args.pairs * 2, 2))
    pairs = list(zip(idxs[::2], idxs[1::2]))[:args.pairs]

    res = []
    for r in [float(x) for x in args.ratios.split(",")]:
        rng = np.random.default_rng(7)
        layout = make_layout(patches, r, rng) if r > 0 else []
        ef, eo, ed = [], [], []
        for a, b in pairs:
            i1 = cv2.resize(cv2.imread(colors[a]), (SZ, SZ))
            i2 = cv2.resize(cv2.imread(colors[b]), (SZ, SZ))
            dt = (b - a) / 25.0
            c1, boxes = paste(i1, patches, layout, 0)
            c2, _ = paste(i2, patches, layout, dt)
            Rf, _ = estimate_R(c1, c2, K, None)
            m_or = np.zeros((SZ, SZ), np.uint8)
            for x0, y0, x1, y1 in boxes:
                cv2.rectangle(m_or, (max(0,x0-5), max(0,y0-5)),
                              (min(SZ,x1+5), min(SZ,y1+5)), 1, -1)
            Ro, _ = estimate_R(c1, c2, K, m_or)
            det = yolo.predict(c1, verbose=False, conf=0.25)[0]
            m_de = np.zeros((SZ, SZ), np.uint8)
            for box in det.boxes.xyxy.cpu().numpy():
                x0, y0, x1, y1 = map(int, box)
                cv2.rectangle(m_de, (max(0,x0-6), max(0,y0-6)),
                              (min(SZ,x1+6), min(SZ,y1+6)), 1, -1)
            Rd, _ = estimate_R(c1, c2, K, m_de)
            Rgt = pose_w2c(b) @ pose_w2c(a).T
            for R, arr in ((Rf, ef), (Ro, eo), (Rd, ed)):
                if R is not None:
                    arr.append(rot_angle(R @ Rgt.T))
        row = {"ratio": r,
               "err_full": float(np.median(ef)) if ef else None,
               "err_oracle": float(np.median(eo)) if eo else None,
               "err_detect": float(np.median(ed)) if ed else None,
               "n_full": len(ef), "n_oracle": len(eo), "n_detect": len(ed)}
        res.append(row)
        print(f"ratio {r:.2f}: full {row['err_full']}  oracle "
              f"{row['err_oracle']}  detect {row['err_detect']}"
              f" (n={row['n_full']}/{row['n_oracle']}/{row['n_detect']})",
              flush=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print("saved", args.out)


if __name__ == "__main__":
    main()