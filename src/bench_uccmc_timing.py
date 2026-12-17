#!/usr/bin/env python3
"""Single-thread CPU microbenchmark for CMC + UC-CMC overhead + tracker update.

Measures ms/frame on 4 VisDrone test-dev sequences (first 120 frames each):
  - SOF warp estimation (BoxMOT)
  - Phase correlation (256-px)
  - UC-CMC fit_stats + exact-similarity projection + position_var + grow_uncertain
  - Tracker update (ByteTrack, OC-SORT, BoT-SORT) under off, sof, and uc_fcb
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import cv2
import numpy as np

import bench_data
import bench_prep as P
import uccmc
from bench_track import run_tracking
from bench_warp_variants import to_sim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="visdrone")
    ap.add_argument("--split", default="test-dev")
    ap.add_argument("--det-tag", default="v11l_1280")
    ap.add_argument("--seqs", type=int, default=4)
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--out", default="/data/work/bench_runs/uccmc_timing.json")
    a = ap.parse_args()

    cv2.setNumThreads(1)
    seqs = bench_data.load(a.dataset, a.split)
    step = max(1, len(seqs) // a.seqs)
    seqs = seqs[::step][:a.seqs]
    cal = json.loads((P.CACHE / "uccmc_calib_visdrone_v11l_1280.json").read_text())

    res = {"threads": 1, "frames_per_seq": a.frames, "seqs": {}}
    for s in seqs:
        T = min(s.T, a.frames)
        frames = [cv2.imread(f) for f in s.frames[:T]]
        dets = P.load_dets(P.cache_dir(a.dataset, a.split) / "det" / a.det_tag / f"{s.name}.npz")[:T]
        masks = [d[d[:, 4] >= P.MASK_CONF, :4].astype(np.float64) for d in dets]
        sub_seq = bench_data.Seq(s.name, s.frames[:T], s.W, s.H, s.gt, s.ign, s.classes)

        r = {"W": s.W, "H": s.H, "T": T}
        t0 = time.perf_counter()
        P.warps_boxmot("sof", frames, dets, sub_seq)
        r["sof_ms"] = 1000.0 * (time.perf_counter() - t0) / T

        t0 = time.perf_counter()
        w_raw, stats = uccmc.record_sof_stats(frames, masks)
        w_sof = to_sim(w_raw)
        r["sof_plus_ucstats_ms"] = 1000.0 * (time.perf_counter() - t0) / T
        r["ucstats_overhead_ms"] = max(0.0, r["sof_plus_ucstats_ms"] - r["sof_ms"])

        t0 = time.perf_counter()
        vx, vy, rp = P.phase_dose(frames, s.W, s.H)
        w_pc = P.warps_pc(vx, vy)
        r["pc_ms"] = 1000.0 * (time.perf_counter() - t0) / T

        w_ucf, bad = uccmc.fallback_warps(w_sof, w_pc, stats[:, 0])
        var_fb = cal["fallback_var_work2"] * (s.W / 256.0) ** 2
        fstats = uccmc.frame_stats(stats, bad, s.W, s.H, var_fb, cal["fallback_rot2_rad2"])

        for tr in ("bytetrack", "ocsort", "botsort"):
            for arm, w_use, fs_use in (("off", None, None), ("sof", w_sof, None), ("uc_fcb", w_ucf, fstats)):
                t0 = time.perf_counter()
                run_tracking(tr, arm, sub_seq, dets, w_use, {}, False, fstats=fs_use)
                r[f"{tr}_{arm}_ms"] = 1000.0 * (time.perf_counter() - t0) / T

        res["seqs"][s.name] = r
        print(s.name, {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}, flush=True)

    keys = [k for k in next(iter(res["seqs"].values())) if k.endswith("_ms")]
    res["median_ms"] = {k: float(np.median([d[k] for d in res["seqs"].values()])) for k in keys}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print("MEDIAN ms/frame:", {k: round(v, 3) for k, v in res["median_ms"].items()}, flush=True)
    print("TIMING_DONE", flush=True)


if __name__ == "__main__":
    main()
