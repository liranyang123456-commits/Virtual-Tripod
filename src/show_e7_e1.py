#!/usr/bin/env python3
"""Print E7 and E1v2 result summaries from the server result files."""
import json

import numpy as np


def e7(path="/data/work/expE7_results.json"):
    r = json.load(open(path))
    print(f"===== E7 (area x delta), n={len(r)}")
    print(f"{'area':>5s} {'delta':>6s} | {'absorb':>6s} {'mres':>5s} {'bias_px':>7s} | "
          f"{'full':>6s} {'oracle':>6s} {'det':>6s} {'m2@.5':>6s} {'m2@.75':>6s}")
    for x in r:
        m25 = x.get("err_m2_0.5")
        m275 = x.get("err_m2_0.75")
        print(f"{x['area']:5.2f} {x['delta']:+6.1f} | {x['absorption']:6.2f} "
              f"{x['mres']:5.2f} {x['bias']:+7.2f} | {x['err_full']:6.3f} "
              f"{x['err_oracle']:6.3f} {x['err_detector']:6.3f} "
              f"{m25 if m25 is not None else float('nan'):6.3f} "
              f"{m275 if m275 is not None else float('nan'):6.3f}")


def e1v2(path="/data/work/expE1v2_results.json"):
    r = json.load(open(path))
    print(f"\n===== E1v2, n_clips={len(r)}")
    arms = ("full", "no_dyn", "no_nonrigid", "rigid_only")
    errs = {a: [] for a in arms}
    inls = {a: [] for a in arms}
    for x in r:
        line = f"{x['scene']}/{x['traj']}: dose_med {np.median(x['dose']):.3f} " \
               f"n={x['n_pairs']}"
        for a in arms:
            e = x["arms"][a]["err"]
            i = x["arms"][a]["inl"]
            if e:
                errs[a].append(np.median(e))
                inls[a].append(np.mean(i))
                line += f"  {a} {np.median(e):.2f}({np.mean(i):.0f})"
        print(line)
    print("--- pooled medians (deg) and mean inliers:")
    for a in arms:
        print(f"  {a:12s}: err {np.median(errs[a]):.3f}  inl {np.mean(inls[a]):.0f}"
              f"  (n={len(errs[a])})")
    cov = [x.get("coverage") for x in r if "coverage" in x]
    if cov:
        print("--- mask coverage (mean over clips):")
        for a in arms:
            print(f"  {a:12s}: {np.mean([c[a] for c in cov]):.3f}")


if __name__ == "__main__":
    e7()
    e1v2()
