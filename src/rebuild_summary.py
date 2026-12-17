#!/usr/bin/env python3
"""Rebuild a ladder/noise summary JSON from per-sequence files in a dir,
optionally processing the missing sequences first (single process)."""
import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon


def rebuild(res, arms, ref, out):
    res.sort(key=lambda r: r["seq"])
    n = sum(r["arms"]["off"]["m"]["num_objects"] for r in res)
    print(f"\n===== {len(res)} seqs, {int(n)} GT boxes")

    def dp(mota, r0):
        d = mota - np.array([x["arms"][r0]["m"]["mota"] for x in res])
        if not (d != 0).any():
            return f"{d.mean():+.4f}"
        return f"{d.mean():+.4f} ({wilcoxon(d).pvalue:.3f})"

    print(f"{'arm':8s} {'MOTA_pool':>9s} {'MOTA':>7s} {'IDF1':>7s} {'IDSW':>6s} "
          f"{'FN':>6s} {'FP':>6s} {'dev_px':>7s}  vs off (p)     vs ref (p)")
    for arm in arms:
        fp = sum(x["arms"][arm]["m"]["num_false_positives"] for x in res)
        fn = sum(x["arms"][arm]["m"]["num_misses"] for x in res)
        sw = sum(x["arms"][arm]["m"]["num_switches"] for x in res)
        mota = np.array([x["arms"][arm]["m"]["mota"] for x in res])
        dev = np.nanmean([x["arms"][arm].get("dev_px", np.nan)
                          for x in res])
        dpo = dp(mota, "off") if arm != "off" else "-"
        dpr = dp(mota, ref) if arm not in ("off", ref) else \
            ("ref" if arm == ref else "-")
        print(f"{arm:8s} {1 - (fp + fn + sw) / n:9.4f} {mota.mean():7.4f} "
              f"{np.mean([x['arms'][arm]['m']['idf1'] for x in res]):7.4f} "
              f"{int(sw):6d} {int(fn):6d} {int(fp):6d} {dev:7.2f}  "
              f"{dpo:>13s} {dpr:>13s}")
    print("\nper-sequence MOTA:")
    print("seq".ljust(22) + "".join(a.rjust(9) for a in arms))
    for r in res:
        print(r["seq"].ljust(22) + "".join(
            f"{r['arms'][a]['m']['mota']:9.4f}" for a in arms))
    Path(out).write_text(json.dumps({"arms": list(arms), "seqs": res}))
    print("saved", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--arms", required=True, help="comma-separated")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--script", default=None,
                    help="module for single-seq processing (e.g. "
                         "exp_e5b_ladder) when sequences are missing")
    ap.add_argument("--split", default="val")
    ap.add_argument("--cache-dir", default="/data/work/e5_cache_val")
    args = ap.parse_args()
    arms = tuple(args.arms.split(","))
    have = {Path(f).stem for f in glob.glob(f"{args.dir}/*.json")}
    import sys
    VR = (f"/data/datasets/visdrone-vid/VisDrone2019-VID-{args.split}/"
          f"VisDrone2019-VID-{args.split}")
    allseq = {os.path.basename(p) for p in glob.glob(f"{VR}/sequences/*")}
    missing = sorted(allseq - have)
    res = [json.load(open(f)) for f in sorted(glob.glob(f"{args.dir}/*.json"))]
    if missing:
        print("missing sequences:", missing)
        if args.script:
            mod = __import__(args.script)
            for name in missing:
                print(f"processing {name} (single-process)...")
                r = mod.process_sequence((name, args.dir, args.cache_dir,
                                          0, args.split))
                if r:
                    res.append(r)
        else:
            print("no --script given; rebuilding from existing files only")
    rebuild(res, arms, args.ref, args.out)


if __name__ == "__main__":
    main()
