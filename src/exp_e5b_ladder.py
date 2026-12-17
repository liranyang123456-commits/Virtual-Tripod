#!/usr/bin/env python3
"""E5b: CMC estimator ladder under the E5 protocol.

Same tracker (OcSort, BoxMOT 26 defaults) and the same cached detections
as E5; only the camera-motion estimator changes.  Question: does a more
accurate ego estimate widen the high-dose gain that the default estimator
leaves on the table (E5: ~2.5 MOTA points in accelerating high-speed
frames)?

Ladder
  off      : no CMC
  pc256    : translation only, phase correlation on 256-px frames
  sof192   : BoxMOT default (LK on <=48 corners at 192 px, partial affine)
  sof640   : same estimator at 640 px with 300 corners
  orb / sift / ecc : BoxMOT estimators at their defaults (scale 0.15)
  siftH    : SIFT@640 + RANSAC homography, detector-gated (GMC-style)
  siftE    : SIFT@640 + essential matrix -> rotation-only homography,
             detector-gated (the Exp-E2 estimator); solutions that are
             implausible (rotation > 12 deg/frame, or centre displacement
             inconsistent with the independent phase-correlation
             translation) are rejected and fall back to siftH, else identity

Output format matches exp_e5_mot_v2.py so exp_e5_analyze.py can be reused
(run it with --ref sof192).
"""
import argparse
import dataclasses
import glob
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from exp_e5_mot_v2 import (detect_all, evaluate, load_gt, phase_dose,
                           recall_proxy, vr)

ARMS = ("off", "pc256", "sof192", "sof640", "orb", "sift", "ecc",
        "siftH", "siftE")
REF = "sof192"
SZ = 640
F_EST = 0.7
MAX_ROT_DEG = 12.0        # per frame; above this a rotation is implausible


class ReplayCMC:
    """CMC adapter that replays precomputed per-frame warps."""

    grayscale = False
    requires_frame_pixels = False

    def __init__(self, warps):
        self.warps = warps
        self.k = 0

    def apply(self, img, dets=None):
        H = (self.warps[self.k] if self.k < len(self.warps)
             else np.eye(2, 3, dtype=np.float32))
        self.k += 1
        return H

    def reset(self):
        self.k = 0


def build_cmc(kind):
    from boxmot.trackers.common.motion.cmc.registry import get_cmc_method
    from boxmot.trackers.common.motion.cmc.sof import SOF
    if kind == "sof192":
        return SOF()
    if kind == "sof640":
        c = SOF(target_width=SZ)
        c.feature_params["maxCorners"] = 300
        return c
    if kind in ("orb", "sift", "ecc"):
        return get_cmc_method(kind)()
    raise ValueError(kind)


def centre_shift(H, W, Hh):
    """Displacement of the image centre under a 2x3 affine or 3x3 warp."""
    H = np.asarray(H, dtype=np.float64)
    if H.shape == (2, 3):
        H = np.vstack([H, [0, 0, 1]])
    c = np.array([W / 2, Hh / 2, 1.0])
    q = H @ c
    return q[:2] / q[2] - c[:2]


def plausible(H, vpc, resp):
    """Centre displacement must agree with the independent phase-
    correlation translation where that measurement is informative."""
    if not np.isfinite(resp) or resp < 0.2:
        return True
    return float(np.hypot(*(centre_shift(H, W_, Hh_) - vpc))) <= \
        max(6.0, 1.5 * float(np.hypot(*vpc)))


W_, Hh_ = 0, 0            # image size for `plausible`, set in est_warps


def est_warps(frames, dets, W, Hh, vx, vy, rp):
    """Warps for the precomputed estimators; frame 0 is the identity."""
    global W_, Hh_
    W_, Hh_ = W, Hh
    n = len(frames)
    sx = SZ / W
    sh = max(1, round(Hh * sx))
    small = [cv2.cvtColor(cv2.resize(im, (SZ, sh), interpolation=cv2.INTER_AREA),
                         cv2.COLOR_BGR2GRAY) for im in frames]
    S = np.diag([W / SZ, Hh / sh, 1.0])
    Si = np.linalg.inv(S)
    K = np.array([[F_EST * SZ, 0, SZ / 2], [0, F_EST * SZ, sh / 2], [0, 0, 1]])
    Ki = np.linalg.inv(K)
    sift = cv2.SIFT_create(nfeatures=10000)
    bf = cv2.BFMatcher()
    out = {"pc256": [np.eye(2, 3, dtype=np.float32)],
           "siftH": [np.eye(3, dtype=np.float32)],
           "siftE": [np.eye(3, dtype=np.float32)]}
    ninl, rej = [0], {"siftH": 0, "siftE": 0, "siftE_to_siftH": 0}
    for k in range(1, n):
        vpc = np.array([vx[k], vy[k]])
        out["pc256"].append(np.array([[1, 0, vx[k]], [0, 1, vy[k]]],
                                     np.float32))
        keep = np.full((sh, SZ), 255, np.uint8)
        d = dets[k - 1]
        for x0, y0, x1, y1 in d[:, :4] if len(d) else []:
            cv2.rectangle(keep, (int(x0 * sx) - 6, int(y0 * sx) - 6),
                          (int(x1 * sx) + 6, int(y1 * sx) + 6), 0, -1)
        H_ok, E_ok, ni = None, None, 0
        k1, d1 = sift.detectAndCompute(small[k - 1], keep)
        k2, d2 = sift.detectAndCompute(small[k], None)
        if d1 is not None and d2 is not None and len(k1) >= 10 \
                and len(k2) >= 10:
            good = []
            for kn in bf.knnMatch(d1, d2, k=2):
                if len(kn) < 2:                 # newer cv2 returns flat lists
                    continue
                a, b = kn[0], kn[1]
                if b is not None and a.distance < 0.75 * b.distance:
                    good.append(a)
            if len(good) >= 10:
                p1 = np.float32([k1[g.queryIdx].pt for g in good])
                p2 = np.float32([k2[g.trainIdx].pt for g in good])
                try:
                    Hm, hin = cv2.findHomography(p1, p2, cv2.RANSAC, 2.0)
                    if Hm is not None and hin is not None and hin.sum() >= 10:
                        Hm = Hm / Hm[2, 2]
                        if 0.3 < abs(np.linalg.det(Hm[:2, :2])) < 3.0:
                            H_ok = (S @ Hm @ Si).astype(np.float32)
                            ni = int(hin.sum())
                    E, inl = cv2.findEssentialMat(p1, p2, K, cv2.RANSAC,
                                                  0.999, 1.5)
                    if E is not None and E.shape == (3, 3):
                        sel = inl.ravel() > 0
                        if sel.sum() >= 8:
                            _, R, _, _ = cv2.recoverPose(E, p1[sel], p2[sel], K)
                            E_ok = (S @ (K @ R @ Ki) @ Si).astype(np.float32)
                            ang = np.degrees(np.arccos(np.clip(
                                (np.trace(R) - 1) / 2, -1, 1)))
                            if ang > MAX_ROT_DEG or not plausible(E_ok, vpc, rp[k]):
                                rej["siftE"] += 1
                                E_ok = None
                except cv2.error:
                    pass
        if H_ok is not None and not plausible(H_ok, vpc, rp[k]):
            rej["siftH"] += 1
            H_ok = None
        if E_ok is None and H_ok is not None:
            rej["siftE_to_siftH"] += 1
            E_ok = H_ok
        out["siftH"].append(H_ok if H_ok is not None else out["siftH"][-1])
        out["siftE"].append(E_ok if E_ok is not None else out["siftE"][-1])
        ninl.append(ni)
    return out, ninl, rej


def run_arm(arm, frames, dets, warps):
    from boxmot.trackers.ocsort.tracker import OcSort
    from boxmot.trackers.ocsort.config import OcSortConfig
    cv2.setRNGSeed(0)
    cfg = dataclasses.replace(OcSortConfig(), use_cmc=(arm != "off"),
                              cmc_method="sof")
    tr = OcSort(config=cfg)
    log = []
    if arm != "off":
        tr.cmc = ReplayCMC(warps[arm]) if arm in warps else build_cmc(arm)
        orig = tr.cmc.apply

        def logged(img, d_=None):
            H = orig(img, d_)
            log.append(np.asarray(H, dtype=np.float64).copy())
            return H
        tr.cmc.apply = logged
    out = {}
    for i, im in enumerate(frames):
        r = tr.update(dets[i], im)
        if isinstance(r, tuple):
            r = r[0]
        if r is None:
            r = np.zeros((0, 8), np.float32)
        out[i + 1] = np.asarray(r)
    return out, log


def process_sequence(job):
    name, out_dir, cache_dir, limit, split = job
    done = Path(out_dir) / f"{name}.json"
    if done.exists() and not limit:            # resume: skip finished seqs
        print(f"[{name}] already done, skip", flush=True)
        return json.load(open(done))
    cv2.setNumThreads(4)
    t0 = time.time()
    root = vr(split)
    paths = sorted(glob.glob(f"{root}/sequences/{name}/*.jpg"))
    if limit:
        paths = paths[:limit]
    gt, _ = load_gt(f"{root}/annotations/{name}.txt")
    if len(paths) < 2 or not gt:
        print(f"[{name}] skip ({len(paths)} frames)", flush=True)
        return None
    with ThreadPoolExecutor(16) as ex:
        frames = list(ex.map(cv2.imread, paths))
    Hh, W = frames[0].shape[:2]
    nfr = len(frames)
    sw, sh = 256, max(1, round(Hh * 256 / W))
    with ThreadPoolExecutor(16) as ex:
        small = list(ex.map(
            lambda im: cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY),
                                  (sw, sh), interpolation=cv2.INTER_AREA
                                  ).astype(np.float32), frames))
    cache = None if limit else Path(cache_dir) / f"{name}.pkl"
    dets = detect_all(frames, cache)
    vx, vy, rp = phase_dose(small, W)
    warps, ninl, rej = est_warps(frames, dets, W, Hh, vx, vy, rp)
    t_est = time.time() - t0

    ngt = np.zeros(nfr, dtype=int)
    for fid, (g, _) in gt.items():
        if 1 <= fid <= nfr:
            ngt[fid - 1] = len(g)
    inf = np.isfinite(vx) & (np.hypot(vx, vy) > 1.0)    # informative motion
    res = {"seq": name, "split": split, "n_frames": nfr, "width": W,
           "height": Hh, "n_gt": int(sum(len(x[0]) for x in gt.values())),
           "gt_area_ratio": 0.0, "median_gt_h": 1.0,
           "recall": {"rec25": recall_proxy(dets, gt, 0.25),
                      "rec60": recall_proxy(dets, gt, 0.6)},
           "siftH_inliers": ninl, "rejected": rej, "arms": {},
           "dose": {"vx": np.round(vx, 3).tolist(),
                    "vy": np.round(vy, 3).tolist(),
                    "resp": np.round(rp, 3).tolist()}}
    vpc = np.stack([vx, vy], 1)
    for arm in ARMS:
        pred, log = run_arm(arm, frames, dets, warps)
        m, ev, _ = evaluate(pred, gt)
        ids = set()
        for p in pred.values():
            if len(p):
                ids.update(p[:, 4].astype(int).tolist())
        sof = np.zeros((nfr, 4))
        dev = float("nan")
        if log:
            cs = np.array([centre_shift(H, W, Hh) for H in log])
            sof[nfr - len(log):, 0] = np.hypot(cs[:, 0], cs[:, 1])
            sof[nfr - len(log):, 1:3] = cs
            sel = inf[nfr - len(log):]
            if sel.any():
                dev = float(np.hypot(*(cs[sel] - vpc[nfr - len(log):][sel]).T
                                     ).mean())
        res["arms"][arm] = {
            "m": m, "n_ids": len(ids), "dev_px": dev,
            "events": [[k + 1, *ev[k].tolist(), int(ngt[k])]
                       for k in range(nfr)],
            "sof": np.round(sof, 3).tolist()}
        print(f"[{name}] {arm:7s} MOTA {m['mota']:.4f} IDF1 {m['idf1']:.4f} "
              f"IDSW {int(m['num_switches'])} FN {int(m['num_misses'])} "
              f"dev {dev:.2f}px", flush=True)
    with open(Path(out_dir) / f"{name}.json", "w") as f:
        json.dump(res, f)
    print(f"[{name}] done est {t_est:.0f}s total {time.time() - t0:.0f}s "
          f"siftH inliers median {np.median(ninl):.0f} rejected {rej}",
          flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--out-dir", default="/data/work/e5b")
    ap.add_argument("--cache-dir", default="/data/work/e5_cache_val")
    ap.add_argument("--out", default="/data/work/expE5b_results.json")
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--only", default="")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    VR = vr(args.split)
    names = sorted(os.path.basename(p) for p in glob.glob(f"{VR}/sequences/*"))
    if args.only:
        names = [n for n in names if any(k in n for k in args.only.split(","))]
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    jobs = [(n, args.out_dir, args.cache_dir, args.limit, args.split)
            for n in names]
    t0 = time.time()
    with mp.get_context("spawn").Pool(min(args.workers, len(jobs))) as pool:
        res = [r for r in pool.imap_unordered(process_sequence, jobs) if r]
    res.sort(key=lambda r: r["seq"])
    n = sum(r["arms"]["off"]["m"]["num_objects"] for r in res)
    from scipy.stats import wilcoxon

    def dp(mota, ref):
        d = mota - np.array([r["arms"][ref]["m"]["mota"] for r in res])
        if not (d != 0).any():
            return f"{d.mean():+.4f}      "
        return f"{d.mean():+.4f} ({wilcoxon(d).pvalue:.3f})"

    print("\n===== LADDER (pooled / mean over sequences)")
    print(f"{'arm':8s} {'MOTA_pool':>9s} {'MOTA':>7s} {'IDF1':>7s} {'IDSW':>5s} "
          f"{'FN':>6s} {'FP':>5s} {'dev_px':>6s}  {'vs off (p)':>16s} "
          f"{'> ' + REF + ' (p)':>18s}")
    for arm in ARMS:
        fp = sum(r["arms"][arm]["m"]["num_false_positives"] for r in res)
        fn = sum(r["arms"][arm]["m"]["num_misses"] for r in res)
        sw = sum(r["arms"][arm]["m"]["num_switches"] for r in res)
        mota = np.array([r["arms"][arm]["m"]["mota"] for r in res])
        dev = np.nanmean([r["arms"][arm]["dev_px"] for r in res])
        print(f"{arm:8s} {1 - (fp + fn + sw) / n:9.4f} {mota.mean():7.4f} "
              f"{np.mean([r['arms'][arm]['m']['idf1'] for r in res]):7.4f} "
              f"{int(sw):5d} {int(fn):6d} {int(fp):5d} {dev:6.2f}  "
              f"{dp(mota, 'off'):>16s} {dp(mota, REF):>18s}")
    print("\n===== PER-SEQUENCE MOTA")
    print("seq".ljust(22) + "".join(a.rjust(9) for a in ARMS))
    for r in res:
        print(r["seq"].ljust(22) + "".join(
            f"{r['arms'][a]['m']['mota']:9.4f}" for a in ARMS))
    print("\n===== ESTIMATOR SANITY (per sequence: siftH inlier median / "
          "rejections)")
    for r in res:
        print(f"{r['seq']:22s} inliers {np.median(r['siftH_inliers']):5.0f}  "
              f"rej {r['rejected']}")
    with open(args.out, "w") as f:
        json.dump({"arms": list(ARMS), "seqs": res}, f)
    print("saved", args.out, f"({len(res)} seqs, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
