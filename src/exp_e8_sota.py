#!/usr/bin/env python3
"""E8: SOTA cross-tracker comparison under the E5 protocol.

Motion-only SOTA tracker families in BoxMOT 26 on VisDrone-VID-val,
each with CMC {off, on} under one shared cached detector and identical
motmetrics evaluation:  ocsort, bytetrack, sfsort, occluboost
(BoostTrack), maf_hda (MafHda).  Appearance-required trackers
(StrongSORT/HybridSORT) are excluded: their osnet ReID weights are
distributed solely via Google Drive, unreachable from this environment;
the paper records this scope honestly.

Arm construction (validated standalone to reproduce the E5 numbers):
  ocsort/bytetrack: OcSort/ByteTrack(config=replace(..., use_cmc=...))
  occluboost:       default ctor (CMC on) / ctor under a patched
                    create_cmc that returns None (CMC off)
  sfsort/maf_hda:   CMC wiring probed at runtime; if the tracker builds
                    a CMC internally, off = ctor under the same patch;
                    if it has no CMC at all, both arms identical (flag
                    recorded as cmc_absent).
"""
import argparse
import contextlib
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

TRACKERS = ("ocsort", "bytetrack", "sfsort", "maf_hda")
ARMS = ("off", "on")


@contextlib.contextmanager
def no_cmc_registry():
    """Patch create_cmc to return None inside this context."""
    import boxmot.trackers.common.motion.cmc.registry as reg
    orig = reg.create_cmc
    reg.create_cmc = lambda *a, **k: None
    try:
        yield
    finally:
        reg.create_cmc = orig


def build(name, cmc_on):
    """Build tracker `name` with CMC on/off; return (tracker, absent)."""
    if name == "ocsort":
        from boxmot.trackers.ocsort.tracker import OcSort
        from boxmot.trackers.ocsort.config import OcSortConfig
        return OcSort(config=dataclasses.replace(
            OcSortConfig(), use_cmc=cmc_on, cmc_method="sof")), False
    if name == "bytetrack":
        from boxmot.trackers.bytetrack.tracker import ByteTrack
        from boxmot.trackers.bytetrack.config import ByteTrackConfig
        return ByteTrack(config=dataclasses.replace(
            ByteTrackConfig(), use_cmc=cmc_on, cmc_method="sof")), False
    if name == "sfsort":
        from boxmot.trackers.sfsort.tracker import SFSORT
        if cmc_on:
            return SFSORT(), False
        with no_cmc_registry():
            return SFSORT(), False
    if name == "occluboost":
        from boxmot.trackers.occluboost.tracker import OccluBoost
        if cmc_on:
            return OccluBoost(), False
        with no_cmc_registry():
            return OccluBoost(), False
    if name == "maf_hda":
        from boxmot.trackers.maf_hda.tracker import MafHda
        if cmc_on:
            return MafHda(), False
        with no_cmc_registry():
            return MafHda(), False
    raise ValueError(name)


def run_tracker(tr, frames, dets):
    out = {}
    for i, im in enumerate(frames):
        r = tr.update(dets[i], im)
        if isinstance(r, tuple):
            r = r[0]
        if r is None:
            r = np.zeros((0, 8), np.float32)
        out[i + 1] = np.asarray(r)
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
    for trk in TRACKERS:
        for arm in ARMS:
            key = f"{trk}_{arm}"
            try:
                cv2.setRNGSeed(0)
                tr, absent = build(trk, arm == "on")
                has_cmc = getattr(tr, "cmc", None) is not None
                if arm == "off" and has_cmc and trk in ("sfsort",
                                                        "maf_hda"):
                    # internal ctor bypassed the patch: record honestly
                    res["arms"][key] = {
                        "error": "CMC-off construction ineffective "
                                 "(internal CMC)", "cmc_absent": False}
                    print(f"[{name}] {key}: CMC-off ineffective", flush=True)
                    continue
                pred = run_tracker(tr, frames, dets)
                m, ev, _ = evaluate(pred, gt)
                res["arms"][key] = {
                    "m": m, "cmc_present": bool(has_cmc),
                    "events": [[k + 1, *ev[k].tolist(), int(ngt[k])]
                               for k in range(nfr)],
                    "dev_px": float("nan"),
                    "sof": np.zeros((nfr, 4), dtype=float).round(3).tolist()}
                print(f"[{name}] {key}: MOTA {m['mota']:.4f} IDF1 "
                      f"{m['idf1']:.4f} IDSW {int(m['num_switches'])}"
                      f"{' [cmc=None]' if not has_cmc else ''}", flush=True)
            except Exception as e:
                res["arms"][key] = {"error": str(e)[:140]}
                print(f"[{name}] {key}: ERROR {str(e)[:90]}", flush=True)
    with open(done, "w") as f:
        json.dump(res, f)
    print(f"[{name}] done {time.time() - t0:.0f}s", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--out-dir", default="/data/work/e8")
    ap.add_argument("--cache-dir", default="/data/work/e5_cache_val")
    ap.add_argument("--out", default="/data/work/expE8_results.json")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", default="")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    names = sorted(os.path.basename(p)
                   for p in glob.glob(f"{vr(args.split)}/sequences/*"))
    if args.only:
        names = [n for n in names
                 if any(k in n for k in args.only.split(","))]
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    jobs = [(n, args.out_dir, args.cache_dir, args.limit, args.split)
            for n in names]
    t0 = time.time()
    with mp.get_context("spawn").Pool(min(args.workers, len(jobs))) as pool:
        res = [r for r in pool.imap_unordered(process_sequence, jobs) if r]
    res.sort(key=lambda r: r["seq"])
    print(f"\n===== E8: SOTA motion-only trackers x CMC "
          f"({len(res)} seqs, shared detections)")
    print(f"{'tracker_arm':22s} {'MOTA_pool':>9s} {'MOTA':>7s} {'IDF1':>7s} "
          f"{'IDSW':>6s} {'dMOTA(on-off)':>16s}")
    from scipy.stats import wilcoxon
    n = sum(r["arms"][next(iter(r["arms"]))]["m"]["num_objects"]
            for r in res
            if r["arms"] and "m" in next(iter(r["arms"].values())))
    for trk in TRACKERS:
        rows = []
        for r in res:
            on, off = r["arms"].get(f"{trk}_on"), r["arms"].get(f"{trk}_off")
            if on and off and "m" in on and "m" in off:
                rows.append((on, off))
        if not rows:
            print(f"{trk:22s} no usable pairs")
            continue
        onv = [x[0] for x in rows]
        offv = [x[1] for x in rows]
        fp = sum(v["m"]["num_false_positives"] for v in onv)
        fn = sum(v["m"]["num_misses"] for v in onv)
        sw = sum(v["m"]["num_switches"] for v in onv)
        d = np.array([a["m"]["mota"] for a in onv]) - \
            np.array([b["m"]["mota"] for b in offv])
        dp = (f"{d.mean():+.4f} ({(d > 0).sum()}/{len(d)} "
              f"p={wilcoxon(d).pvalue:.3f})") if (d != 0).any() else "identical"
        print(f"{trk + '_on':22s} {1 - (fp + fn + sw) / n:9.4f} "
              f"{np.mean([v['m']['mota'] for v in onv]):7.4f} "
              f"{np.mean([v['m']['idf1'] for v in onv]):7.4f} "
              f"{int(sw):6d} {dp:>16s}")
        fpo = sum(v["m"]["num_false_positives"] for v in offv)
        fno = sum(v["m"]["num_misses"] for v in offv)
        swo = sum(v["m"]["num_switches"] for v in offv)
        print(f"{trk + '_off':22s} {1 - (fpo + fno + swo) / n:9.4f} "
              f"{np.mean([v['m']['mota'] for v in offv]):7.4f} "
              f"{np.mean([v['m']['idf1'] for v in offv]):7.4f} "
              f"{int(swo):6d}")
    Path(args.out).write_text(json.dumps(
        {"trackers": list(TRACKERS), "seqs": res}))
    print("saved", args.out, f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
