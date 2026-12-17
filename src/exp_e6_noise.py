#!/usr/bin/env python3
"""E6: pose-noise-to-MOTA transfer ("how accurate is accurate enough").

Same tracker (OcSort, BoxMOT 26 defaults) and the same cached detections
as E5/E5b.  A single good baseline ego estimate per frame (siftH: SIFT
@640 + RANSAC homography, detector-gated) is perturbed by a random
rotation about the image centre with std sigma, and the resulting CMC
warp is replayed into the tracker.  Arms:

  off      : no CMC
  clean    : siftH, unperturbed
  n{sigma} : siftH composed with Rot(theta_k), theta_k = sigma * z_k,
             z_k a fixed standard-normal sequence (nested across sigma so
             arms differ only in scale), about the image centre

Rotation about the image centre displaces a pixel at radius r by
theta * r; with VisDrone geometry this is the image-level surrogate of
ego-rotation error.  Output matches the exp_e5_mot_v2 schema, so
exp_e5_analyze.py --ref clean bins the degradation by ego dose.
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
from exp_e5b_ladder import ReplayCMC, centre_shift, est_warps

SIGMAS_DEG = (0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0)
REF = "clean"


def sof_warps(frames, dets):
    """Production-baseline warps: BoxMOT's SOF run exactly as the tracker
    runs it (current frame + current detections)."""
    from boxmot.trackers.common.motion.cmc.registry import create_cmc
    cmc = create_cmc("sof")
    warps = [np.eye(2, 3, dtype=np.float64)]
    for i in range(1, len(frames)):
        d = dets[i][:, :4] if len(dets[i]) else None
        warps.append(np.asarray(cmc.apply(frames[i], d), np.float64))
    return warps


def arm_name(s):
    return "clean" if s == 0.0 else f"n{s:g}"


def noisy_warp(H, theta, cx, cy):
    """Compose a 3x3 (or 2x3) warp with a rotation about (cx, cy)."""
    H = np.asarray(H, dtype=np.float64)
    if H.shape == (2, 3):
        H = np.vstack([H, [0.0, 0.0, 1.0]])
    c, s = np.cos(theta), np.sin(theta)
    C = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1.0]])
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    return (C @ R @ np.linalg.inv(C) @ H)


def run_arm(arm, frames, dets, warps):
    from boxmot.trackers.ocsort.tracker import OcSort
    from boxmot.trackers.ocsort.config import OcSortConfig
    cv2.setRNGSeed(0)
    cfg = dataclasses.replace(OcSortConfig(), use_cmc=(arm != "off"),
                              cmc_method="sof")
    tr = OcSort(config=cfg)
    log = []
    if arm != "off":
        tr.cmc = ReplayCMC(warps)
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
    name, out_dir, cache_dir, limit, split, split_baseline = job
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
    if split_baseline == "sof":
        Hs = sof_warps(frames, dets)
        rej = {}
    else:
        base, _, rej = est_warps(frames, dets, W, Hh, vx, vy, rp)
        Hs = base["siftH"]
    z = np.random.default_rng(11).standard_normal(nfr)  # fixed field

    ngt = np.zeros(nfr, dtype=int)
    for fid, (g, _) in gt.items():
        if 1 <= fid <= nfr:
            ngt[fid - 1] = len(g)
    res = {"seq": name, "split": split, "n_frames": nfr, "width": W,
           "height": Hh, "n_gt": int(sum(len(x[0]) for x in gt.values())),
           "gt_area_ratio": 0.0, "median_gt_h": 1.0,
           "recall": {"rec25": recall_proxy(dets, gt, 0.25),
                      "rec60": recall_proxy(dets, gt, 0.6)},
           "rejected": rej, "arms": {},
           "dose": {"vx": np.round(vx, 3).tolist(),
                    "vy": np.round(vy, 3).tolist(),
                    "resp": np.round(rp, 3).tolist()}}
    for sig in SIGMAS_DEG:
        arm = arm_name(sig)
        warps = [noisy_warp(H, np.radians(sig) * z[k], W / 2, Hh / 2)
                 for k, H in enumerate(Hs)]
        pred, log = run_arm(arm, frames, dets, warps)
        m, ev, _ = evaluate(pred, gt)
        ids = set()
        for p in pred.values():
            if len(p):
                ids.update(p[:, 4].astype(int).tolist())
        res["arms"][arm] = {
            "m": m, "n_ids": len(ids), "sigma_deg": sig,
            "events": [[k + 1, *ev[k].tolist(), int(ngt[k])]
                       for k in range(nfr)],
            "sof": np.round(np.array(
                [centre_shift(H, W, Hh) for H in log]), 3).tolist()
            if log else []}
        print(f"[{name}] {arm:6s} MOTA {m['mota']:.4f} IDF1 {m['idf1']:.4f} "
              f"IDSW {int(m['num_switches'])} FN {int(m['num_misses'])}",
              flush=True)
    with open(Path(out_dir) / f"{name}.json", "w") as f:
        json.dump(res, f)
    print(f"[{name}] done {time.time() - t0:.0f}s", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--out-dir", default="/data/work/e6")
    ap.add_argument("--cache-dir", default="/data/work/e5_cache_val")
    ap.add_argument("--out", default="/data/work/expE6_results.json")
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--only", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--baseline", default="siftH", choices=["siftH", "sof"])
    args = ap.parse_args()
    VR = vr(args.split)
    names = sorted(os.path.basename(p) for p in glob.glob(f"{VR}/sequences/*"))
    if args.only:
        names = [n for n in names if any(k in n for k in args.only.split(","))]
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    jobs = [(n, args.out_dir, args.cache_dir, args.limit, args.split,
             args.baseline)
            for n in names]
    t0 = time.time()
    with mp.get_context("spawn").Pool(min(args.workers, len(jobs))) as pool:
        res = [r for r in pool.imap_unordered(process_sequence, jobs) if r]
    res.sort(key=lambda r: r["seq"])
    # num_objects is the GT box count, identical across arms; E6 arms have
    # no "off" entry, so take it from any arm.
    n = sum(r["arms"][next(iter(r["arms"]))]["m"]["num_objects"]
            for r in res)
    from scipy.stats import wilcoxon

    def dp(mota, ref):
        d = mota - np.array([r["arms"][ref]["m"]["mota"] for r in res])
        if not (d != 0).any():
            return f"{d.mean():+.4f}"
        return f"{d.mean():+.4f} ({wilcoxon(d).pvalue:.3f})"

    print(f"\n===== POSE NOISE -> MOTA (baseline {REF} = {args.baseline})")
    print(f"{'arm':6s} {'sigma':>7s} {'MOTA_pool':>9s} {'MOTA':>7s} {'IDF1':>7s} "
          f"{'IDSW':>5s} {'FN':>6s}  {'vs clean (p)':>14s}")
    arm_sig = ([(arm_name(s), f"{s:g} deg" if s else "0")
                for s in SIGMAS_DEG]
               + ([("off", "-")] if "off" in res[0]["arms"] else []))
    for arm, sig in arm_sig:
        if arm not in res[0]["arms"]:
            continue
        fp = sum(r["arms"][arm]["m"]["num_false_positives"] for r in res)
        fn = sum(r["arms"][arm]["m"]["num_misses"] for r in res)
        sw = sum(r["arms"][arm]["m"]["num_switches"] for r in res)
        mota = np.array([r["arms"][arm]["m"]["mota"] for r in res])
        print(f"{arm:6s} {sig:>7s} {1 - (fp + fn + sw) / n:9.4f} "
              f"{mota.mean():7.4f} "
              f"{np.mean([r['arms'][arm]['m']['idf1'] for r in res]):7.4f} "
              f"{int(sw):5d} {int(fn):6d}  "
              f"{dp(mota, REF) if arm != REF else 'reference':>14s}")
    with open(args.out, "w") as f:
        json.dump({"seqs": res,
                   "sigma_deg": list(SIGMAS_DEG)}, f)
    print("saved", args.out, f"({len(res)} seqs, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
