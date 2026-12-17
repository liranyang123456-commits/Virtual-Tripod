#!/usr/bin/env python3
"""E5b-more: additional CMC estimators and smoothing, under the E5 protocol.

Same tracker (OcSort, BoxMOT 26 defaults) and cached detections as E5;
only the camera-motion warp changes.  Arms beyond the E5b ladder:

  fb        : dense Farneback flow @640, median translation (naturally
              robust to dynamic objects -- no gating at all)
  affine    : full affine (estimateAffine2D) on detector-gated SIFT
              matches (generalization of GMC's partial model)
  siftH_raw : homography on UNGATED SIFT matches (the pure arXiv:2605.22605
              GMC baseline)
  sm04/sm07 : detector-gated siftH with exponential smoothing of the warp
              (alpha 0.4 / 0.7) -- tests the time-smoothing hypothesis
  vt        : "Virtual Tripod CMC" candidate = gated siftH + smoothing
              (alpha 0.55) + plausibility fallback to previous warp

Output matches the E5/E5b schema; off/sof192 reference numbers come from
the E5b v2 run.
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

from exp_e5_mot_v2 import detect_all, evaluate, load_gt, phase_dose, vr
from exp_e5b_ladder import (SZ, centre_shift, plausible,
                            ReplayCMC)

F_EST = 0.7
ARMS = ("fb", "affine", "pa", "siftH_raw", "sm04", "sm07", "vt")


def smooth_warp(H, prev, alpha):
    """EMA of near-rigid warps; renormalize the projective row."""
    H = np.asarray(H, np.float64)
    if prev is None:
        return H
    S = alpha * H + (1 - alpha) * np.asarray(prev, np.float64)
    S /= S[2, 2]
    return S


def est_warps_more(frames, dets, W, Hh, vx, vy, rp):
    """Warps for the additional arms; frame 0 is the identity."""
    n = len(frames)
    sx = SZ / W
    sh = max(1, round(Hh * sx))
    small = [cv2.cvtColor(cv2.resize(im, (SZ, sh),
                                    interpolation=cv2.INTER_AREA),
                          cv2.COLOR_BGR2GRAY) for im in frames]
    S = np.diag([W / SZ, Hh / sh, 1.0])
    Si = np.linalg.inv(S)
    sift = cv2.SIFT_create(nfeatures=8000)
    bf = cv2.BFMatcher()
    eye3 = np.eye(3, dtype=np.float64)
    out = {a: [eye3] for a in ARMS}
    prev_vt = None
    prev_sm04 = prev_sm07 = None

    for k in range(1, n):
        vpc = np.array([vx[k], vy[k]])
        # ---- dense Farneback median translation
        flow = cv2.calcOpticalFlowFarneback(
            small[k - 1], small[k], None, 0.5, 3, 21, 3, 5, 1.2, 0)
        med = np.median(flow.reshape(-1, 2), axis=0) / sx
        Hfb = np.array([[1, 0, med[0]], [0, 1, med[1]], [0, 0, 1]],
                       np.float64)
        if not plausible(Hfb, vpc, rp[k]):
            Hfb = out["fb"][-1]
        out["fb"].append(Hfb)

        # ---- SIFT matches (gated and ungated)
        keep = np.full((sh, SZ), 255, np.uint8)
        d = dets[k - 1]
        for x0, y0, x1, y1 in d[:, :4] if len(d) else []:
            cv2.rectangle(keep, (int(x0 * sx) - 6, int(y0 * sx) - 6),
                          (int(x1 * sx) + 6, int(y1 * sx) + 6), 0, -1)
        k1g, d1g = sift.detectAndCompute(small[k - 1], keep)
        k1r, d1r = sift.detectAndCompute(small[k - 1], None)
        k2, d2 = sift.detectAndCompute(small[k], None)
        H_aff = H_raw = H_gated = None
        for (d1, k1, slot) in ((d1g, k1g, "g"), (d1r, k1r, "r")):
            if d1 is None or d2 is None or len(k1) < 10 or len(k2) < 10:
                continue
            good = []
            for kn in bf.knnMatch(d1, d2, k=2):
                if len(kn) < 2:
                    continue
                a, b = kn[0], kn[1]
                if b is not None and a.distance < 0.75 * b.distance:
                    good.append(a)
            if len(good) < 10:
                continue
            p1 = np.float32([k1[g.queryIdx].pt for g in good])
            p2 = np.float32([k2[g.trainIdx].pt for g in good])
            try:
                if slot == "g":
                    # partial affine (rotation+uniform scale+translation,
                    # the same model class as BoxMOT's SOF) per frame
                    Ap, inp = cv2.estimateAffinePartial2D(
                        p1, p2, method=cv2.RANSAC, ransacReprojThreshold=2.0)
                    if Ap is not None and inp is not None and inp.sum() >= 10:
                        Hp = np.vstack([Ap, [0, 0, 1]])
                        Hp = S @ Hp @ Si
                        if 0.3 < abs(np.linalg.det(Hp[:2, :2])) < 3.0 \
                                and plausible(Hp, vpc, rp[k]):
                            out["pa"].append(Hp)
                        else:
                            out["pa"].append(out["pa"][-1])
                    else:
                        out["pa"].append(out["pa"][-1])
                    A, ina = cv2.estimateAffine2D(
                        p1, p2, method=cv2.RANSAC, ransacReprojThreshold=2.0)
                    if A is not None and ina is not None and ina.sum() >= 10:
                        Ha = np.vstack([A, [0, 0, 1]])
                        Ha = S @ Ha @ Si
                        if 0.3 < abs(np.linalg.det(Ha[:2, :2])) < 3.0 \
                                and plausible(Ha, vpc, rp[k]):
                            H_aff = Ha
                    Hm, hin = cv2.findHomography(p1, p2, cv2.RANSAC, 2.0)
                    if Hm is not None and hin is not None and hin.sum() >= 10:
                        Hm = Hm / Hm[2, 2]
                        if 0.3 < abs(np.linalg.det(Hm[:2, :2])) < 3.0:
                            Hg = S @ Hm @ Si
                            if plausible(Hg, vpc, rp[k]):
                                H_gated = Hg
                else:
                    Hm, hin = cv2.findHomography(p1, p2, cv2.RANSAC, 2.0)
                    if Hm is not None and hin is not None and hin.sum() >= 10:
                        Hm = Hm / Hm[2, 2]
                        if 0.3 < abs(np.linalg.det(Hm[:2, :2])) < 3.0:
                            Hr = S @ Hm @ Si
                            if plausible(Hr, vpc, rp[k]):
                                H_raw = Hr
            except cv2.error:
                pass
        out["affine"].append(H_aff if H_aff is not None else out["affine"][-1])
        out["siftH_raw"].append(H_raw if H_raw is not None
                                else out["siftH_raw"][-1])
        # ---- smoothing arms on the gated homography
        base = H_gated if H_gated is not None else out["sm04"][-1]
        prev_sm04 = smooth_warp(base, prev_sm04, 0.4)
        prev_sm07 = smooth_warp(base, prev_sm07, 0.7)
        out["sm04"].append(prev_sm04)
        out["sm07"].append(prev_sm07)
        prev_vt = smooth_warp(base, prev_vt, 0.55)
        out["vt"].append(prev_vt)
    return out


def process_sequence(job):
    name, out_dir, cache_dir, limit, split = job
    done = Path(out_dir) / f"{name}.json"
    if done.exists() and not limit:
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
    warps = est_warps_more(frames, dets, W, Hh, vx, vy, rp)
    ngt = np.zeros(nfr, dtype=int)
    for fid, (g, _) in gt.items():
        if 1 <= fid <= nfr:
            ngt[fid - 1] = len(g)
    res = {"seq": name, "split": split, "n_frames": nfr, "width": W,
           "height": Hh, "n_gt": int(sum(len(x[0]) for x in gt.values())),
           "gt_area_ratio": 0.0, "median_gt_h": 1.0,
           "recall": {}, "arms": {},
           "dose": {"vx": np.round(vx, 3).tolist(),
                    "vy": np.round(vy, 3).tolist(),
                    "resp": np.round(rp, 3).tolist()}}
    inf = np.isfinite(vx) & (np.hypot(vx, vy) > 1.0)
    vpc = np.stack([vx, vy], 1)
    for arm in ARMS:
        pred, log = run_arm_more(arm, frames, dets, warps)
        m, ev, _ = evaluate(pred, gt)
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
        res["arms"][arm] = {"m": m,
                            "events": [[k + 1, *ev[k].tolist(), int(ngt[k])]
                                       for k in range(nfr)],
                            "dev_px": dev, "sof": np.round(sof, 3).tolist()}
        print(f"[{name}] {arm:9s} MOTA {m['mota']:.4f} IDF1 {m['idf1']:.4f} "
              f"IDSW {int(m['num_switches'])} FN {int(m['num_misses'])} "
              f"dev {dev:.2f}px", flush=True)
    with open(Path(out_dir) / f"{name}.json", "w") as f:
        json.dump(res, f)
    print(f"[{name}] done {time.time() - t0:.0f}s", flush=True)
    return res


def run_arm_more(arm, frames, dets, warps):
    """run_arm from the ladder but with CMC always on and no boxmot
    estimator construction (all our warps are precomputed)."""
    from boxmot.trackers.ocsort.tracker import OcSort
    from boxmot.trackers.ocsort.config import OcSortConfig
    cv2.setRNGSeed(0)
    cfg = dataclasses.replace(OcSortConfig(), use_cmc=True,
                              cmc_method="sof")
    tr = OcSort(config=cfg)
    tr.cmc = ReplayCMC(warps[arm])
    log = []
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--out-dir", default="/data/work/e5b_more")
    ap.add_argument("--cache-dir", default="/data/work/e5_cache_val")
    ap.add_argument("--out", default="/data/work/expE5b_more_results.json")
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--only", default="")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    names = sorted(os.path.basename(p)
                   for p in glob.glob(f"{vr(args.split)}/sequences/*"))
    if args.only:
        names = [n for n in names if any(k in n for k in args.only.split(","))]
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    jobs = [(n, args.out_dir, args.cache_dir, args.limit, args.split)
            for n in names]
    t0 = time.time()
    with mp.get_context("spawn").Pool(min(args.workers, len(jobs))) as pool:
        res = [r for r in pool.imap_unordered(process_sequence, jobs) if r]
    res.sort(key=lambda r: r["seq"])
    ref = json.load(open("/data/work/expE5b_v2_results.json"))["seqs"] \
        if Path("/data/work/expE5b_v2_results.json").exists() else []
    refmap = {r["seq"]: r for r in ref}
    n = sum(r["arms"][ARMS[0]]["m"]["num_objects"] for r in res)

    def pooled(r, arm):
        fp = sum(x["arms"][arm]["m"]["num_false_positives"] for x in r)
        fn = sum(x["arms"][arm]["m"]["num_misses"] for x in r)
        sw = sum(x["arms"][arm]["m"]["num_switches"] for x in r)
        return 1 - (fp + fn + sw) / n

    print(f"\n===== E5b-more ({len(res)} seqs; refs off/sof192 from v2)")
    print(f"{'arm':10s} {'MOTA_pool':>9s} {'MOTA':>7s} {'IDF1':>7s} {'dev_px':>7s}")
    for nm in ("off", "sof192"):
        if ref:
            fp = sum(x["arms"][nm]["m"]["num_false_positives"] for x in ref)
            fn = sum(x["arms"][nm]["m"]["num_misses"] for x in ref)
            sw = sum(x["arms"][nm]["m"]["num_switches"] for x in ref)
            nn = sum(x["arms"][nm]["m"]["num_objects"] for x in ref)
            print(f"{nm:10s} {1 - (fp + fn + sw) / nn:9.4f} "
                  f"{np.mean([x['arms'][nm]['m']['mota'] for x in ref]):7.4f} "
                  f"{np.mean([x['arms'][nm]['m']['idf1'] for x in ref]):7.4f} "
                  f"{'-':>7s}")
    for arm in ARMS:
        print(f"{arm:10s} {pooled(res, arm):9.4f} "
              f"{np.mean([x['arms'][arm]['m']['mota'] for x in res]):7.4f} "
              f"{np.mean([x['arms'][arm]['m']['idf1'] for x in res]):7.4f} "
              f"{np.nanmean([x['arms'][arm]['dev_px'] for x in res]):7.2f}")
    Path(args.out).write_text(json.dumps({"arms": list(ARMS), "seqs": res}))
    print("saved", args.out, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
