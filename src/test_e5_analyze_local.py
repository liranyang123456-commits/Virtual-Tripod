#!/usr/bin/env python3
"""Local functional test of exp_e5_analyze.py on synthetic result files.

Builds result directories with the same JSON schema as exp_e5_mot_v2.py /
exp_e5b_ladder.py and runs the analysis end to end (no server needed).
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def make_set(root, arms, n_seq, n_fr, split, seed, gain_scale=1.0):
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for s in range(n_seq):
        vx = np.zeros(n_fr)
        vy = np.zeros(n_fr)
        for k in range(1, n_fr):
            vx[k] = vx[k - 1] + rng.normal(0, 0.3)
            vy[k] = vy[k - 1] + rng.normal(0, 0.3)
        v = np.hypot(vx, vy)
        vx[0] = vy[0] = np.nan
        rank = np.argsort(np.argsort(np.nan_to_num(v))) / (n_fr - 1)
        ngt = rng.integers(20, 60, n_fr)
        res = {"seq": f"seq{s:02d}", "split": split, "n_frames": n_fr,
               "width": 1920, "height": 1080, "n_gt": int(ngt.sum()),
               "gt_area_ratio": 0.2, "median_gt_h": 50.0,
               "recall": {"rec25": 0.7, "rec60": 0.45}, "arms": {},
               "dose": {"vx": np.round(vx, 3).tolist(),
                        "vy": np.round(vy, 3).tolist(),
                        "resp": [0.9] * n_fr}}
        for arm in arms:
            base = {"off": 0.0}.get(arm, 0.02)
            events = []
            for k in range(n_fr):
                # miss rate rises with dose for off, less so for CMC arms
                miss = 0.55 + 0.25 * rank[k] - gain_scale * base * rank[k] * 3
                miss = float(np.clip(miss, 0.2, 0.95))
                ev = [k + 1, int(rng.poisson(0.5)), int(round(miss * ngt[k])),
                      int(rng.poisson(0.4)), int(ngt[k])]
                events.append(ev)
            fp = sum(e[1] for e in events)
            fn = sum(e[2] for e in events)
            sw = sum(e[3] for e in events)
            n = sum(e[4] for e in events)
            res["arms"][arm] = {
                "m": {"mota": 1 - (fp + fn + sw) / n, "idf1": 0.5,
                      "motp": 0.6, "num_switches": sw,
                      "num_false_positives": fp, "num_misses": fn,
                      "num_objects": n, "num_unique_objects": 100.0,
                      "precision": 0.7, "recall": 0.5},
                "n_ids": 90, "dev_px": 1.0, "events": events,
                "sof": np.round(np.c_[np.hypot(vx, vy), vx, vy,
                                      np.zeros(n_fr)], 3).tolist()}
        json.dump(res, open(root / f"seq{s:02d}.json", "w"))
    return root


def main():
    top = Path(tempfile.mkdtemp(prefix="e5test_"))
    a = make_set(top / "val", ("off", "naive", "gated", "oracle"), 4, 240,
                 "val", 0)
    b = make_set(top / "train", ("off", "naive", "gated", "oracle"), 6, 200,
                 "train", 1, 0.6)
    c = make_set(top / "ladder", ("off", "pc256", "sof192", "sof640",
                                  "siftH", "siftE"), 4, 240, "val", 2, 1.5)
    for d, ref, extra, fig in ((a, "gated", b, False), (a, "gated", b, True),
                               (c, "sof192", None, True)):
        cmd = [sys.executable, str(HERE / "exp_e5_analyze.py"),
               "--dir", str(d), "--ref", ref, "--out", str(top / "o.json"),
               "--fig", str(top / "f.png"), "--no-sens"]
        if extra is not None:
            cmd += ["--extra-dirs", str(extra)]
        if not fig:
            cmd += ["--no-fig"]
        r = subprocess.run(cmd, cwd=str(HERE), capture_output=True, text=True)
        tail = (r.stdout + r.stderr).strip().splitlines()
        print(f"=== {d.name} ref={ref} extra={extra is not None} fig={fig}: "
              f"rc={r.returncode}; {len(tail)} lines")
        if r.returncode != 0:
            print("\n".join(tail[-25:]))
        else:
            for ln in tail:
                if any(t in ln for t in ("interaction", "speed=hi", "bin 4",
                                         "vs off:", "figure failed", "saved")):
                    print("   ", ln[:230])
    print("tmp:", top)


if __name__ == "__main__":
    main()
