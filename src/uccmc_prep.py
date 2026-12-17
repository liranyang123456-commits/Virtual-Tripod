#!/usr/bin/env python3
"""Stage A for UC-CMC: SOF fit statistics, fallback warps and diagnostics.

For every sequence of <dataset>/<split> (caches of bench_prep.py):
  cmc/<det_tag>/uc_stats/<seq>.npy   (T, 6) status, n, pbar_x, pbar_y, d2, s2
                                     from BoxMOT's own SOF run (uccmc.py);
                                     the recorded warps must equal the cached
                                     cmc/<det_tag>/sof__boxmot (or sof) warps
  cmc/<det_tag>/uc_f/<seq>.npy       SOF exact-similarity warps, failure
                                     frames replaced by the phase-correlation
                                     translation (arms uc_f, uc_fc, uc_fcb and
                                     ucn_<sigma> replay these)
  uccmc_diag_<det_tag>.json          failure rate overall, per within-sequence
                                     dose quintile and per relative-dose bin;
                                     with --calibrate also the fallback
                                     variance (development split only)

  python3 uccmc_prep.py --dataset visdrone --split val --det-tag v11l_1280 \
      --calibrate
  python3 uccmc_prep.py --dataset visdrone --split test-dev --det-tag v11l_1280

Calibration (on the development split only, then frozen): over frames in
which SOF succeeds, the per-coordinate variance of phase correlation is
estimated as half the median squared difference between the SOF and the
phase-correlation displacement of the image centre, in units of the
256-px working frame of phase correlation (bench_track.py rescales it by
(W/256)^2, so VisDrone val calibrates both benchmarks), and the
unmodelled rotation as the median squared SOF rotation (phase
correlation estimates no rotation).
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import bench_data
import uccmc
from bench_prep import MASK_CONF, cache_dir, load_dets, load_frames
from rel_dose import frame_size

REL_EDGES = (0.0, 0.05, 0.1, 0.25, 0.5, np.inf)


def centre_disp(W3, W, H):
    c = np.array([W / 2, H / 2, 1.0])
    q = np.einsum("tij,j->ti", W3, c)
    return q[:, :2] / q[:, 2:3] - c[:2]


def process(job):
    dataset, split, name, det_tag = job
    t0 = time.time()
    seq = [s for s in bench_data.load(dataset, split) if s.name == name][0]
    root = cache_dir(dataset, split)
    cdir = root / "cmc" / det_tag
    dets = load_dets(root / "det" / det_tag / f"{name}.npz")
    masks = [d[d[:, 4] >= MASK_CONF, :4].astype(np.float64) for d in dets]
    frames = load_frames(seq)
    warps, stats = uccmc.record_sof_stats(frames, masks)
    ref_p = cdir / "sof__boxmot" / f"{name}.npy"
    if not ref_p.exists():
        ref_p = cdir / "sof" / f"{name}.npy"
    ref = np.load(ref_p)
    if not np.array_equal(warps.astype(np.float32), ref.astype(np.float32)):
        dev = float(np.abs(warps - ref).max())
        raise RuntimeError(f"{name}: recorded SOF warps differ from "
                           f"{ref_p} (max |diff| {dev:.3g})")
    out = cdir / "uc_stats" / f"{name}.npy"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, stats)

    sof_sim = np.load(cdir / "sof" / f"{name}.npy")
    pc = np.load(cdir / "pc" / f"{name}.npy")
    fw, bad = uccmc.fallback_warps(sof_sim, pc, stats[:, 0])
    p = cdir / "uc_f" / f"{name}.npy"
    p.parent.mkdir(parents=True, exist_ok=True)
    np.save(p, fw)

    z = np.load(root / "dose" / f"{name}.npz")
    dose = np.hypot(z["vx"], z["vy"])
    ok = stats[:, 0] == uccmc.OK
    d_sof = centre_disp(sof_sim, seq.W, seq.H)
    d_pc = np.stack([z["vx"], z["vy"]], 1)
    diff2 = (np.sum((d_sof - np.nan_to_num(d_pc)) ** 2, 1)
             / (seq.W / 256.0) ** 2)         # 256-px working units
    rot = np.arctan2(sof_sim[:, 1, 0], sof_sim[:, 0, 0])
    rel = dose / frame_size(seq, seq.T)
    return {"name": name, "T": int(seq.T), "bad": bad.tolist(),
            "status": stats[:, 0].astype(int).tolist(),
            "n": stats[:, 1].tolist(), "dose": np.nan_to_num(dose).tolist(),
            "rel": np.nan_to_num(rel).tolist(),
            "diff2_ok": diff2[ok & (np.arange(seq.T) > 0)].tolist(),
            "rot2_ok": (rot[ok & (np.arange(seq.T) > 0)] ** 2).tolist(),
            "secs": round(time.time() - t0, 1)}


def summarise(res):
    out = {"sequences": len(res)}
    bad = np.concatenate([np.asarray(r["bad"])[1:] for r in res])
    status = np.concatenate([np.asarray(r["status"])[1:] for r in res])
    out["frames"] = int(len(bad))
    out["failure_rate"] = float(bad.mean())
    out["rejected_rate"] = float(np.mean(status == uccmc.REJECTED))
    out["no_fit_rate"] = float(np.mean(status == uccmc.NO_FIT))
    out["median_inliers_ok"] = float(np.median(np.concatenate(
        [np.asarray(r["n"])[1:][np.asarray(r["status"])[1:] == 0]
         for r in res])))
    q_fail = np.zeros(5)
    q_n = np.zeros(5)
    for r in res:                      # within-sequence dose quintiles
        d = np.asarray(r["dose"])[1:]
        b = np.asarray(r["bad"])[1:]
        if len(d) < 5:
            continue
        rank = np.argsort(np.argsort(d, kind="stable"), kind="stable")
        q = np.minimum(rank * 5 // len(d), 4)
        for i in range(5):
            q_fail[i] += b[q == i].mean() if np.any(q == i) else 0.0
            q_n[i] += 1
    out["failure_rate_by_quintile"] = (q_fail / np.maximum(q_n, 1)).tolist()
    rel = np.concatenate([np.asarray(r["rel"])[1:] for r in res])
    idx = np.digitize(rel, REL_EDGES[1:-1])
    out["rel_edges"] = [e for e in REL_EDGES[:-1]]
    out["failure_rate_by_rel_bin"] = [
        float(bad[idx == i].mean()) if np.any(idx == i) else None
        for i in range(len(REL_EDGES) - 1)]
    out["frames_by_rel_bin"] = [int(np.sum(idx == i))
                                for i in range(len(REL_EDGES) - 1)]
    out["per_sequence_failure_rate"] = {
        r["name"]: float(np.mean(np.asarray(r["bad"])[1:])) for r in res}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--det-tag", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--calibrate", action="store_true",
                    help="estimate the fallback variance (development "
                    "split only) and write uccmc_calib_<det_tag>.json")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    seqs = [s.name for s in bench_data.load(a.dataset, a.split)]
    if a.only:
        seqs = [s for s in seqs if s in a.only.split(",")]
    jobs = [(a.dataset, a.split, s, a.det_tag) for s in seqs]
    res = []
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(process, jobs):
            print(f"[{r['name']}] {r['T']} frames, failures "
                  f"{np.mean(r['bad'][1:]):.3f}, {r['secs']}s", flush=True)
            res.append(r)
    root = cache_dir(a.dataset, a.split)
    summ = summarise(res)
    if a.calibrate:
        d2 = np.concatenate([np.asarray(r["diff2_ok"]) for r in res])
        r2 = np.concatenate([np.asarray(r["rot2_ok"]) for r in res])
        cal = {"dataset": a.dataset, "split": a.split, "det_tag": a.det_tag,
               "fallback_var_work2": float(np.median(d2) / 2.0),
               "fallback_rot2_rad2": float(np.median(r2)),
               "frames": int(len(d2))}
        (root.parent / f"uccmc_calib_{a.dataset}_{a.det_tag}.json"
         ).write_text(json.dumps(cal, indent=1))
        summ["calibration"] = cal
    p = root / f"uccmc_diag_{a.det_tag}.json"
    p.write_text(json.dumps(summ, indent=1))
    print(json.dumps({k: v for k, v in summ.items()
                      if k != "per_sequence_failure_rate"}, indent=1))
    print("UCPREP_DONE", flush=True)


if __name__ == "__main__":
    main()
