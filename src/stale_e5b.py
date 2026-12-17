#!/usr/bin/env python3
"""Staleness analysis: per-frame estimators fall back to the previous
warp exactly during fast transients (failed fit => ninl == 0), freezing
compensation when the tracker needs it most.  Correlate, per sequence:
  fail_frac   fraction of frames with a failed homography fit (ninl==0)
  stale_len   median run-length of consecutive failed frames
  dMOTA       sof192 - siftH per sequence (from the ladder results)
"""
import glob
import json
import sys

import numpy as np

DIR = sys.argv[1] if len(sys.argv) > 1 else "/data/work/e5b_v3"


def runs_of_zero(a):
    runs, c = [], 0
    for x in a:
        if x == 0:
            c += 1
        elif c:
            runs.append(c)
            c = 0
    if c:
        runs.append(c)
    return runs


def main():
    rows = []
    for f in sorted(glob.glob(f"{DIR}/*.json")):
        r = json.load(open(f))
        ni = np.array(r.get("siftH_inliers", []), int)
        if len(ni) < 10:
            continue
        fail = float((ni == 0).mean())
        runs = runs_of_zero((ni == 0).astype(int))
        stale = float(np.median(runs)) if runs else 0.0
        m = r["arms"]
        d = (m["sof192"]["m"]["mota"] - m["siftH"]["m"]["mota"])
        # high-dose transient frames: where phase-correlation speed > 4 px
        v = np.hypot(np.array(r["dose"]["vx"], float),
                     np.array(r["dose"]["vy"], float))
        fail_hi = float((ni[2:][v[2:] > 4] == 0).mean()) \
            if (v[2:] > 4).any() else 0.0
        rows.append({"seq": r["seq"], "fail_frac": fail,
                     "fail_frac_hi": fail_hi, "stale_med": stale,
                     "d_mota": d})
    print(f"{'seq':22s} {'fail%':>6s} {'fail@>4px%':>10s} {'stale':>6s} "
          f"{'sof-siftH':>9s}")
    for x in rows:
        print(f"{x['seq']:22s} {100 * x['fail_frac']:6.1f} "
              f"{100 * x['fail_frac_hi']:10.1f} {x['stale_med']:6.1f} "
              f"{x['d_mota']:+9.4f}")
    if len(rows) >= 3:
        ff = [x["fail_frac_hi"] for x in rows]
        dd = [x["d_mota"] for x in rows]
        try:
            from scipy.stats import spearmanr
            print(f"corr(fail@>4px, dMOTA): "
                  f"{spearmanr(ff, dd).correlation:+.2f}")
        except Exception:
            pass


if __name__ == "__main__":
    main()
