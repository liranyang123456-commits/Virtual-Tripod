#!/usr/bin/env python3
"""Final summaries for E5b (estimator ladder) and E6 (pose noise).

E6 per-seq files lack an `off` arm (the script never generated one);
the off arm is taken from the E5b per-seq files, which share the same
tracker, detections and protocol.
"""
import glob
import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon


def pooled(res, arm):
    fp = sum(x["arms"][arm]["m"]["num_false_positives"] for x in res)
    fn = sum(x["arms"][arm]["m"]["num_misses"] for x in res)
    sw = sum(x["arms"][arm]["m"]["num_switches"] for x in res)
    n = sum(x["arms"][x_ref]["m"]["num_objects"] for x in res)
    return 1 - (fp + fn + sw) / n, int(fp), int(fn), int(sw), int(n)


x_ref = "off"


def load(dirpath, need_off_from=None):
    res = [json.load(open(f))
           for f in sorted(glob.glob(f"{dirpath}/*.json"))]
    if need_off_from:
        offs = {Path(f).stem: json.load(open(f))["arms"]["off"]
                for f in glob.glob(f"{need_off_from}/*.json")}
        for r in res:
            r["arms"]["off"] = offs.get(r["seq"])
    return res


def table(res, arms, ref, title):
    print(f"\n===== {title} ({len(res)} seqs)")
    print(f"{'arm':8s} {'MOTA_pool':>9s} {'MOTA_mean':>9s} {'IDF1':>7s} "
          f"{'IDSW':>6s} {'FN':>6s} {'dev_px':>7s}  {'vs off (p)':>13s} "
          f"{'vs ref (p)':>13s}")
    n = sum(x["arms"]["off"]["m"]["num_objects"] for x in res)
    rows = {}
    for arm in arms:
        fp = sum(x["arms"][arm]["m"]["num_false_positives"] for x in res)
        fn = sum(x["arms"][arm]["m"]["num_misses"] for x in res)
        sw = sum(x["arms"][arm]["m"]["num_switches"] for x in res)
        mota = np.array([x["arms"][arm]["m"]["mota"] for x in res])
        idf = np.mean([x["arms"][arm]["m"]["idf1"] for x in res])
        dev = np.nanmean([x["arms"][arm].get("dev_px", np.nan)
                          for x in res])
        rows[arm] = (mota, 1 - (fp + fn + sw) / n)

        def dp(r0):
            d = mota - np.array([x["arms"][r0]["m"]["mota"] for x in res])
            if not (d != 0).any():
                return f"{d.mean():+.4f}"
            return f"{d.mean():+.4f} ({wilcoxon(d).pvalue:.3f})"

        print(f"{arm:8s} {1 - (fp + fn + sw) / n:9.4f} {mota.mean():9.4f} "
              f"{idf:7.4f} {int(sw):6d} {int(fn):6d} {dev:7.2f}  "
              f"{(dp('off') if arm != 'off' else '-'):>13s} "
              f"{(dp(ref) if arm not in ('off', ref) else ('ref' if arm == ref else '-')):>13s}")
    print("\nper-sequence MOTA:")
    print("seq".ljust(22) + "".join(a.rjust(9) for a in arms))
    for r in res:
        print(r["seq"].ljust(22) + "".join(
            f"{r['arms'][a]['m']['mota']:9.4f}" for a in arms))
    return rows


def main():
    import sys
    e5b_dir = sys.argv[1] if len(sys.argv) > 1 else "/data/work/e5b"
    e6_dir = sys.argv[2] if len(sys.argv) > 2 else "/data/work/e6"
    sfx = sys.argv[3] if len(sys.argv) > 3 else ""
    # ---- E5b ladder
    e5b = load(e5b_dir)
    arms5b = ("off", "pc256", "sof192", "sof640", "orb", "sift", "ecc",
              "siftH", "siftE")
    rows5b = table(e5b, arms5b, "sof192", f"E5b: CMC estimator ladder")
    Path(f"/data/work/expE5b{sfx}_results.json").write_text(
        json.dumps({"arms": list(arms5b), "seqs": e5b}))
    print(f"saved /data/work/expE5b{sfx}_results.json")

    # ---- E6 pose noise (off borrowed from E5b files)
    e6 = load(e6_dir, need_off_from=e5b_dir)
    arms6 = ("off", "clean", "n0.05", "n0.1", "n0.25", "n0.5", "n1",
             "n2", "n4")
    rows6 = table(e6, arms6, "clean", "E6: pose noise -> MOTA")
    Path(f"/data/work/expE6{sfx}_results.json").write_text(
        json.dumps({"sigma_deg": [0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0],
                    "seqs": e6}))
    print(f"saved /data/work/expE6{sfx}_results.json")


if __name__ == "__main__":
    main()
