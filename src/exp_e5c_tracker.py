#!/usr/bin/env python3
"""E5c: cross-tracker replication -- ByteTrack x CMC arms on VisDrone-VID-val.

Same protocol as E5 (shared cached detections, motmetrics) but the tracker
is ByteTrack (BoxMOT 26), a Kalman + BYTE-association family, to test
whether the E5 dose--response and gating-equivalence findings replicate
beyond OcSort.  Arms: off | sof (BoxMOT default SOF, detector-gated) |
blind (SOF with generate_mask patched to border-only) | pc256 (phase-
correlation translation replayed).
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

from exp_e5_mot_v2 import (detect_all, evaluate, install_mask_patch, load_gt,
                           phase_dose, MASK, recall_proxy, vr)
from exp_e5b_ladder import ReplayCMC, centre_shift

ARMS = ("off", "sof", "blind", "pc256")


def make_tracker(arm):
    from boxmot.trackers.bytetrack.tracker import ByteTrack
    from boxmot.trackers.bytetrack.config import ByteTrackConfig
    cfg = dataclasses.replace(ByteTrackConfig(), use_cmc=(arm != "off"),
                              cmc_method="sof")
    return ByteTrack(config=cfg)


def run_arm(arm, frames, dets, gt, warps):
    MASK["mode"] = "border" if arm == "blind" else "default"
    MASK["dets"] = None
    cv2.setRNGSeed(0)
    tr = make_tracker(arm)
    log = []
    if arm == "pc256":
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
    MASK["mode"], MASK["dets"] = "default", None
    return out


def pc_warps(vx, vy, rp, W, Hh):
    n = len(vx)
    out = [np.eye(2, 3, dtype=np.float32)]
    for k in range(1, n):
        ok = np.isfinite(vx[k]) and rp[k] >= 0.2
        tx = vx[k] if ok else 0.0
        ty = vy[k] if ok else 0.0
        out.append(np.array([[1, 0, tx], [0, 1, ty]], np.float32))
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
    install_mask_patch()
    warps = pc_warps(vx, vy, rp, W, Hh)
    ngt = np.zeros(nfr, dtype=int)
    for fid, (g, _) in gt.items():
        if 1 <= fid <= nfr:
            ngt[fid - 1] = len(g)
    res = {"seq": name, "split": split, "n_frames": nfr, "width": W,
           "height": Hh, "n_gt": int(sum(len(x[0]) for x in gt.values())),
           "gt_area_ratio": 0.0, "median_gt_h": 1.0,
           "recall": {"rec25": recall_proxy(dets, gt, 0.25),
                      "rec60": recall_proxy(dets, gt, 0.6)},
           "arms": {}, "dose": {"vx": np.round(vx, 3).tolist(),
                                "vy": np.round(vy, 3).tolist(),
                                "resp": np.round(rp, 3).tolist()}}
    for arm in ARMS:
        pred = run_arm(arm, frames, dets, gt, warps)
        m, ev, _ = evaluate(pred, gt)
        res["arms"][arm] = {"m": m,
                            "events": [[k + 1, *ev[k].tolist(), int(ngt[k])]
                                       for k in range(nfr)],
                            "dev_px": float("nan"),
                            "sof": np.round(np.zeros((nfr, 4)), 3).tolist()}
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
    ap.add_argument("--out-dir", default="/data/work/e5c")
    ap.add_argument("--cache-dir", default="/data/work/e5_cache_val")
    ap.add_argument("--out", default="/data/work/expE5c_results.json")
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
    n = sum(r["arms"]["off"]["m"]["num_objects"] for r in res)
    from scipy.stats import wilcoxon

    print(f"\n===== E5c: ByteTrack x CMC ({len(res)} seqs)")
    for arm in ARMS:
        fp = sum(x["arms"][arm]["m"]["num_false_positives"] for x in res)
        fn = sum(x["arms"][arm]["m"]["num_misses"] for x in res)
        sw = sum(x["arms"][arm]["m"]["num_switches"] for x in res)
        mota = np.array([x["arms"][arm]["m"]["mota"] for x in res])
        idf = np.mean([x["arms"][arm]["m"]["idf1"] for x in res])
        line = (f"{arm:6s} MOTA_pool {1 - (fp + fn + sw) / n:.4f} "
                f"MOTA {mota.mean():.4f} IDF1 {idf:.4f} "
                f"IDSW {int(sw)} FN {int(fn)}")
        if arm != "off":
            d = mota - np.array([x["arms"]["off"]["m"]["mota"] for x in res])
            p = wilcoxon(d).pvalue if (d != 0).any() else 1.0
            line += f"  vs off {d.mean():+.4f} ({(d > 0).sum()}/{len(d)}) p={p:.3f}"
        print(line)
    Path(args.out).write_text(json.dumps({"arms": list(ARMS), "seqs": res}))
    print("saved", args.out, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
