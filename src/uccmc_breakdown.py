#!/usr/bin/env python3
"""Split UC-CMC gains into SOF-failure and failure-free sequences.

The fallback component changes only frames in which SOF fails, so any gain
in a sequence without SOF failures comes from the covariance and gate
components. For each subsampled split this prints, per tracker and arm,
the per-sequence HOTA difference to SOF on the failure-free sequences
(mean, sign counts, two-sided Wilcoxon p) and the differences on the
sequences with failures, next to their failure rates.

  python3 uccmc_breakdown.py --dataset visdrone --split val --ks 4,8 \
      --det-tag v11l_1280 --runs bench_runs/visdrone_val_s{k}_v11l_uc
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

TRACKERS = ["bytetrack", "ocsort", "botsort", "deepocsort", "hybridsort",
            "boosttrack"]


def per_seq(run, tracker, arm, key):
    s = json.loads((Path(run) / f"{tracker}__{arm}" / "summary.json")
                   .read_text())
    return (s.get(key) or s["ca"])["per_seq"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--ks", default="4,8")
    ap.add_argument("--det-tag", required=True)
    ap.add_argument("--runs", required=True, help="run dir pattern with {k}")
    ap.add_argument("--arms", default="uc_f,uc_fc,uc_fcb_k2")
    ap.add_argument("--key", default="cw")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    cache = Path(os.environ.get("BENCH_CACHE", "bench_cache"))
    out = {}
    for k in (int(x) for x in a.ks.split(",")):
        split = f"{a.split}_s{k}"
        dg = json.loads((cache / f"{a.dataset}_{split}" /
                         f"uccmc_diag_{a.det_tag}.json").read_text())
        fr = dg["per_sequence_failure_rate"]
        seqs = sorted(fr)
        clean = [q for q in seqs if fr[q] == 0]
        fail = [q for q in seqs if fr[q] > 0]
        q5 = [round(x, 3) for x in dg["failure_rate_by_quintile"]]
        print(f"\n=== {split}: {dg['frames']} frames, SOF failure "
              f"{dg['failure_rate']:.3f} (by dose quintile {q5}), "
              f"median inliers {dg['median_inliers_ok']}")
        print("  failure rate of sequences with failures: " +
              ", ".join(f"{q}={fr[q]:.3f}" for q in fail))
        print(f"  failure-free sequences: {len(clean)} of {len(seqs)}")
        run = a.runs.format(k=k)
        out[split] = {"failure_rate": dg["failure_rate"],
                      "per_sequence_failure_rate": fr, "arms": {}}
        for arm in a.arms.split(","):
            print(f"  {arm}")
            out[split]["arms"][arm] = {}
            for t in TRACKERS:
                s, u = per_seq(run, t, "sof", a.key), per_seq(run, t, arm,
                                                               a.key)
                d = {q: 100 * (u[q]["HOTA"] - s[q]["HOTA"]) for q in seqs}
                dc = np.array([d[q] for q in clean])
                nz = dc[np.abs(dc) > 1e-9]
                p = float(wilcoxon(nz).pvalue) if len(nz) >= 2 else 1.0
                out[split]["arms"][arm][t] = {
                    "clean_mean": float(dc.mean()) if len(dc) else None,
                    "clean_pos": int((dc > 0).sum()),
                    "clean_neg": int((dc < 0).sum()), "clean_p": p,
                    "fail": {q: d[q] for q in fail}}
                fs = "  ".join(f"{q[7:11]}:{d[q]:+.2f}" for q in fail)
                print(f"    {t:10s} failure-free {dc.mean():+.2f} "
                      f"({(dc > 0).sum()}+/{(dc < 0).sum()}- of {len(dc)}, "
                      f"p={p:.3f}) | with failures {fs}")
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
