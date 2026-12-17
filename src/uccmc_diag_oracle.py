#!/usr/bin/env python3
"""SOF failure diagnostic without detection caches.

Runs BoxMOT's SOF (uccmc.record_sof_stats) with ground-truth boxes as the
mask (the oracle arm of the paper; no detector needed) on every sequence
of <dataset>/<split>, measures the phase-correlation dose on the fly, and
reports how often SOF returns the identity (rejected fit or too few
matches), overall, per within-sequence dose quintile and per relative-dose
bin, together with the Proposition-4 position uncertainty of the
successful fits. Nothing is written to the benchmark caches.

  python3 uccmc_diag_oracle.py --dataset uavdt --split test --out diag.json
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import bench_data
import uccmc
from bench_prep import load_frames, oracle_boxes, phase_dose
from rel_dose import frame_size

EDGES = (0.0, 0.05, 0.1, 0.25, 0.5, np.inf)


def one(job):
    dataset, split, name = job
    seq = [s for s in bench_data.load(dataset, split) if s.name == name][0]
    frames = load_frames(seq)
    masks = [m.astype(np.float64) for m in oracle_boxes(seq)]
    _, stats = uccmc.record_sof_stats(frames, masks)
    vx, vy, _ = phase_dose(frames, seq.W, seq.H)
    dose = np.nan_to_num(np.hypot(vx, vy))
    rel = dose / frame_size(seq, seq.T)
    ok = stats[:, 0] == uccmc.OK
    cx, cy = seq.W / 2, seq.H / 2
    with np.errstate(invalid="ignore", divide="ignore"):
        sd_c = np.sqrt(stats[:, 5] / stats[:, 1] * (
            1 + ((cx - stats[:, 2]) ** 2 + (cy - stats[:, 3]) ** 2)
            / stats[:, 4]))
    return {"name": name, "W": seq.W, "H": seq.H,
            "bad": (~ok)[1:].tolist(), "status": stats[1:, 0].tolist(),
            "dose": dose[1:].tolist(), "rel": rel[1:].tolist(),
            "sd_centre_ok": sd_c[1:][ok[1:]].tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    names = [s.name for s in bench_data.load(a.dataset, a.split)]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(one, [(a.dataset, a.split, n) for n in names]))
    bad = np.concatenate([r["bad"] for r in res]).astype(bool)
    status = np.concatenate([r["status"] for r in res])
    rel = np.concatenate([r["rel"] for r in res])
    dose = np.concatenate([r["dose"] for r in res])
    q = []
    for r in res:
        d = np.asarray(r["dose"])
        rk = np.argsort(np.argsort(d, kind="stable"), kind="stable")
        q.append(np.minimum(rk * 5 // max(len(d), 1), 4))
    q = np.concatenate(q)
    idx = np.digitize(rel, EDGES[1:-1])
    out = {
        "dataset": a.dataset, "split": a.split, "frames": int(len(bad)),
        "failure_rate": float(bad.mean()),
        "rejected_rate": float(np.mean(status == uccmc.REJECTED)),
        "no_fit_rate": float(np.mean(status == uccmc.NO_FIT)),
        "failure_rate_by_quintile": [float(bad[q == i].mean())
                                     for i in range(5)],
        "failure_rate_by_rel_bin": [
            float(bad[idx == i].mean()) if np.any(idx == i) else None
            for i in range(5)],
        "frames_by_rel_bin": [int(np.sum(idx == i)) for i in range(5)],
        "failure_rate_dose_gt5": (float(bad[dose > 5].mean())
                                  if np.any(dose > 5) else None),
        "frames_dose_gt5": int(np.sum(dose > 5)),
        "sd_centre_px_median": float(np.nanmedian(np.concatenate(
            [r["sd_centre_ok"] for r in res]))),
        "per_sequence": {r["name"]: {"failure_rate": float(np.mean(r["bad"])),
                                     "max_dose": float(np.max(r["dose"]))}
                         for r in res},
    }
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "per_sequence"},
                     indent=1))
    worst = sorted(out["per_sequence"].items(),
                   key=lambda kv: -kv[1]["failure_rate"])[:6]
    for n, v in worst:
        print(n, v)
    print("DIAG_DONE", flush=True)


if __name__ == "__main__":
    main()
