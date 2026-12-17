#!/usr/bin/env python3
"""E7: soft contamination -- absorption, bias, and segment adjudication.

Mechanism.  A dynamic point is indistinguishable from a static one, in a
single pair, iff its image displacement differs from the static flow at
its location by less than the estimator's inlier threshold tau.  Patches
that follow the static flow plus a residual Delta (along the flow
direction) are *absorbed* as inliers and bias the ego estimate
("apparent-static" contamination); patches displaced against the flow
(E3's regime) are hard outliers that RANSAC rejects harmlessly.  This
experiment sweeps Delta around zero and measures, against Mid-Air GT
rotation:

  absorption  -- fraction of patch-area matches inlier in the full-frame fit
  bias        -- signed pull of the full-frame fit toward the patch motion
  arms        -- full | oracle (pasted boxes) | detector (best.pt boxes)
                 | m2lite (grid-cell adjudication, residual medians)

Pairs: native Mid-Air frames; real VisDrone object patches pasted so that
in frame b each patch sits at (its frame-a position) + (clean-pair static
flow) + Delta * unit-flow-direction.  One match set per composite pair is
shared by all arms; only the subset fed to the essential-matrix RANSAC
changes.

Prediction under test: per-match RANSAC rejects only |Delta| > tau,
whereas aggregating k matches in a cell rejects |Delta| >~ tau/sqrt(k).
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
from exp_e2_v3 import rot_angle                      # noqa: E402
from midair_inject import quat_to_R, rotvec           # noqa: E402

SZ = 640
F_EST = 0.7
TAU = 1.5              # matches exp_e2_v3's essential-matrix threshold
CELL = 64              # px, adjudication grid for m2lite
MARGIN = 40           # px, patch layout margin (must cover flow+|Delta|)
DELTAS = (-3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0)
AREAS = (0.20, 0.40)


def load_patches(yolo, n_want=48):
    root = ("/data/datasets/visdrone-vid/VisDrone2019-VID-val/"
            "VisDrone2019-VID-val/sequences")
    patches = []
    for seq in sorted(glob.glob(f"{root}/*"))[:3]:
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


def match_sift(g1, g2):
    sift = cv2.SIFT_create(nfeatures=10000)
    k1, d1 = sift.detectAndCompute(g1, None)
    k2, d2 = sift.detectAndCompute(g2, None)
    if d1 is None or d2 is None or len(k1) < 10 or len(k2) < 10:
        return None, None
    good = []
    for kn in cv2.BFMatcher().knnMatch(d1, d2, k=2):
        if len(kn) < 2:                     # newer cv2 returns flat lists
            continue
        a, b = kn[0], kn[1]
        if b is not None and a.distance < 0.75 * b.distance:
            good.append(a)
    if len(good) < 10:
        return None, None
    return (np.float32([k1[g.queryIdx].pt for g in good]),
            np.float32([k2[g.trainIdx].pt for g in good]))


def estimate_R_pts(p1, p2, K):
    """exp_e2_v3.estimate_R's estimator on explicit point sets."""
    if p1 is None or len(p1) < 10:
        return None, 0, None
    try:
        E, inl = cv2.findEssentialMat(p1, p2, K, method=cv2.RANSAC,
                                      prob=0.999, threshold=TAU)
    except cv2.error:
        return None, 0, None
    if E is None or E.shape != (3, 3):
        return None, 0, None
    sel = inl.ravel() > 0
    if sel.sum() < 8:
        return None, int(sel.sum()), None
    _, R, _, _ = cv2.recoverPose(E, p1[sel], p2[sel], K)
    return R, int(sel.sum()), sel


def affine_of(p1, p2, sel):
    A, _ = cv2.estimateAffinePartial2D(p1[sel], p2[sel], method=cv2.RANSAC,
                                      ransacReprojThreshold=3.0)
    if A is None:
        return None, None
    r = np.linalg.norm(p2 - (p1 @ A[:, :2].T + A[:, 2]), axis=1)
    return A, r


def make_layout(patches, ratio, rng):
    fa = SZ * SZ
    want = int(fa * ratio)
    layout, total = [], 0
    for p in patches:
        if total >= want:
            break
        s = 0.9 + 0.6 * rng.random()
        pw, ph = int(p.shape[1] * s), int(p.shape[0] * s)
        if pw < 16 or ph < 16 or pw >= SZ - 2 * MARGIN \
                or ph >= SZ - 2 * MARGIN:
            continue
        layout.append((int(rng.uniform(MARGIN, SZ - MARGIN - pw)),
                       int(rng.uniform(MARGIN, SZ - MARGIN - ph)),
                       pw, ph))
        total += pw * ph
    return layout


def paste_at(frame, patches, layout, shift):
    """Paste patches at layout + shift; returns composite and patch boxes."""
    out = frame.copy()
    boxes = []
    for (x0, y0, pw, ph), p in zip(layout, cycle(patches)):
        xb, yb = int(round(x0 + shift[0])), int(round(y0 + shift[1]))
        if not (MARGIN <= xb and xb + pw <= SZ - MARGIN
                and MARGIN <= yb and yb + ph <= SZ - MARGIN):
            continue
        out[yb:yb + ph, xb:xb + pw] = cv2.resize(p, (pw, ph))
        boxes.append((xb, yb, xb + pw, yb + ph))
    return out, boxes


def mask_of(boxes, shape, pad=0):
    m = np.zeros(shape, np.uint8)
    for x0, y0, x1, y1 in boxes:
        cv2.rectangle(m, (max(0, int(x0 - pad)), max(0, int(y0 - pad))),
                      (min(shape[1], int(x1 + pad)), min(shape[0], int(y1 + pad))),
                      1, -1)
    return m


def cell_adjudicate(p1, r_full, delta_thresh, min_k=5):
    keep = np.ones(len(p1), bool)
    cx, cy = (p1[:, 0] // CELL).astype(int), (p1[:, 1] // CELL).astype(int)
    for gx in range(0, int(np.ceil(SZ / CELL))):
        for gy in range(0, int(np.ceil(SZ / CELL))):
            sel = (cx == gx) & (cy == gy)
            if sel.sum() >= min_k:
                if float(np.median(r_full[sel])) > delta_thresh:
                    keep &= ~sel
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/data/datasets/midair/Kite_training/sunny")
    ap.add_argument("--traj", default="trajectory_0000")
    ap.add_argument("--out", default="/data/work/expE7_results.json")
    ap.add_argument("--pairs", type=int, default=40)
    ap.add_argument("--areas", default=",".join(str(a) for a in AREAS))
    ap.add_argument("--deltas", default=",".join(str(d) for d in DELTAS))
    ap.add_argument("--m2-deltas", default="0.5,0.75")
    ap.add_argument("--flow-lo", type=float, default=4.0)
    ap.add_argument("--flow-hi", type=float, default=25.0)
    ap.add_argument("--stride", type=int, default=3,
                    help="frame gap between sampled pairs")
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
    if len(patches) < 8:
        print("not enough patches; abort", flush=True)
        return
    K = np.array([[F_EST * SZ, 0, SZ / 2], [0, F_EST * SZ, SZ / 2],
                  [0, 0, 1]], np.float64)
    deltas = [float(x) for x in args.deltas.split(",")]
    areas = [float(x) for x in args.areas.split(",")]
    m2d = [float(x) for x in args.m2_deltas.split(",")]

    # informative pairs: clean static flow within [lo, hi] px
    s0 = len(colors) // 3
    idxs = list(range(s0, s0 + 2 * args.pairs * args.stride,
                     args.stride))
    pairs = []
    for a, b in zip(idxs[::2], idxs[1::2]):
        im1 = cv2.resize(cv2.imread(colors[a]), (SZ, SZ))
        im2 = cv2.resize(cv2.imread(colors[b]), (SZ, SZ))
        p1, p2 = match_sift(cv2.cvtColor(im1, cv2.COLOR_BGR2GRAY),
                           cv2.cvtColor(im2, cv2.COLOR_BGR2GRAY))
        if p1 is None:
            continue
        flow = np.median(p2 - p1, axis=0)
        A, _ = affine_of(p1, p2, np.ones(len(p1), bool))
        if A is None:
            continue
        if args.flow_lo <= np.hypot(*flow) <= args.flow_hi:
            pairs.append((a, b, im1, im2, flow, A))
        if len(pairs) >= args.pairs:
            break
    print(f"{len(pairs)} informative pairs "
          f"(clean flow {args.flow_lo}-{args.flow_hi} px)", flush=True)
    if len(pairs) < 10:
        print("too few pairs; abort", flush=True)
        return

    res = []
    for ratio in areas:
        rng = np.random.default_rng(7)
        layout = make_layout(patches, ratio, rng)
        for delta in deltas:
            rows = []
            for a, b, im1, im2, flow, A_clean in pairs:
                u = flow / max(np.hypot(*flow), 1e-6)
                shift = flow + delta * u
                c1, boxes_a = paste_at(im1, patches, layout, (0.0, 0.0))
                c2, _ = paste_at(im2, patches, layout, shift)
                p1, p2 = match_sift(cv2.cvtColor(c1, cv2.COLOR_BGR2GRAY),
                                    cv2.cvtColor(c2, cv2.COLOR_BGR2GRAY))
                if p1 is None or len(p1) < 20:
                    continue
                Rgt = pose_w2c(b) @ pose_w2c(a).T
                mp = mask_of(boxes_a, (SZ, SZ), pad=2)
                in_a = np.array([mp[int(y), int(x)] > 0 for x, y in p1])
                det = yolo.predict(c1, verbose=False, conf=0.25)[0]
                mdet = np.zeros((SZ, SZ), np.uint8)
                for x0, y0, x1, y1 in det.boxes.xyxy.cpu().numpy():
                    cv2.rectangle(mdet, (int(x0 - 6), int(y0 - 6)),
                                  (int(x1 + 6), int(y1 + 6)), 1, -1)
                in_det = np.array([mdet[int(y), int(x)] > 0
                                   for x, y in p1]) if mdet.any() else \
                    np.zeros(len(p1), bool)
                Rf, nf, sel = estimate_R_pts(p1, p2, K)
                A_full, r_full = affine_of(p1, p2, sel) \
                    if sel is not None and sel.sum() else (None, None)
                if Rf is None or A_full is None:
                    continue
                Ro, no, _ = (estimate_R_pts(p1[~in_a], p2[~in_a], K)
                             if (~in_a).sum() >= 10 else (None, 0, None))
                Rd, nd, _ = (estimate_R_pts(p1[~in_det], p2[~in_det], K)
                             if (~in_det).sum() >= 10 else (None, 0, None))
                m2 = {}
                for dth in m2d:
                    if r_full is not None:
                        keep = cell_adjudicate(p1, r_full, dth)
                        Rm, nm, _ = estimate_R_pts(p1[keep], p2[keep], K) \
                            if keep.sum() >= 10 else (None, 0, None)
                        m2[dth] = (rot_angle(Rm @ Rgt.T) if Rm is not None
                                   else None, nm, int((~keep).sum()))
                # absorption + measured residual at patch centres
                abs_rate = (float(sel[in_a].mean()) if in_a.any() else None)
                if boxes_a:
                    pc = np.array([[(x0 + x1) / 2, (y0 + y1) / 2]
                                   for x0, y0, x1, y1 in boxes_a])
                    ref = pc @ A_full[:, :2].T + A_full[:, 2]
                    tgt = pc + shift
                    mres = float(np.median(np.linalg.norm(tgt - ref, axis=1)))
                    d_along = float(np.median((tgt - ref) @ u))
                else:
                    mres = d_along = None
                # bias: signed flow change of the fit at image centre
                c0 = np.array([SZ / 2, SZ / 2])
                bias = float(((A_full[:, :2] @ c0 + A_full[:, 2])
                              - (A_clean[:, :2] @ c0 + A_clean[:, 2])) @ u)
                rows.append({
                    "a": a, "b": b, "flow": flow.tolist(),
                    "absorption": abs_rate, "mres": mres, "d_along": d_along,
                    "bias": bias, "n_matches": len(p1),
                    "n_patch_matches": int(in_a.sum()),
                    "full": (rot_angle(Rf @ Rgt.T), nf),
                    "oracle": (rot_angle(Ro @ Rgt.T) if Ro is not None
                               else None, no),
                    "detector": (rot_angle(Rd @ Rgt.T) if Rd is not None
                                 else None, nd),
                    "m2lite": {str(k): v for k, v in m2.items()}})
            if rows:
                def med(key, sub=None):
                    vals = [(r[sub][key] if sub else r[key]) for r in rows]
                    errs = [v[0] for v in vals
                            if v is not None and v[0] is not None]
                    return float(np.median(errs)) if errs else None
                rec = {"area": ratio, "delta": delta, "n": len(rows),
                       "absorption": float(np.median(
                           [r["absorption"] for r in rows
                            if r["absorption"] is not None])),
                       "mres": float(np.median(
                           [r["mres"] for r in rows if r["mres"] is not None])),
                       "bias": float(np.median(
                           [r["bias"] for r in rows])),
                       "err_full": med("full"), "err_oracle": med("oracle"),
                       "err_detector": med("detector"),
                       **{f"err_m2_{k}": med(str(k), "m2lite")
                          for k in m2d}}
                res.append(rec)
                print(f"area {ratio:.2f} delta {delta:+.1f}: absorb "
                      f"{rec['absorption']:.2f} mres {rec['mres']:.2f} "
                      f"bias {rec['bias']:+.2f}px | full "
                      f"{rec['err_full']:.3f} oracle {rec['err_oracle']:.3f} "
                      f"det {rec['err_detector']:.3f} "
                      + " ".join(f"m2@{k} {rec[f'err_m2_{k}']:.3f}"
                                 for k in m2d), flush=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print("saved", args.out)


if __name__ == "__main__":
    main()
