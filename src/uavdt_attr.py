#!/usr/bin/env python3
"""CMC gain on UAVDT-M test by the benchmark's own sequence attributes
(weather, flying altitude, camera view) and by measured dose.

Per-sequence HOTA gains come from the per_seq entries of
<runs>/<tracker>__<arm>/summary.json; attributes from M_attr (bench_data);
sequence median dose from dump_dose.py's dose_stats.json.

  python uavdt_attr.py --runs bench_runs/uavdt_test_v11l \
      --dose bench_runs/uavdt_test_v11l/dose_stats.json --out uavdt_attr.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

import bench_data

GROUPS = {"weather": ("daylight", "night", "fog"),
          "altitude": ("low-alt", "medium-alt", "high-alt"),
          "view": ("front-view", "side-view", "bird-view")}


def per_seq(runs, arm):
    s = json.load(open(Path(runs) / arm / "summary.json"))
    return s["ca"]["per_seq"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--dose", required=True)
    ap.add_argument("--trackers", default="bytetrack,ocsort,botsort,"
                    "deepocsort,hybridsort,boosttrack")
    ap.add_argument("--arm", default="sof")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    seqs = {s.name: s for s in bench_data.load("uavdt", "test")}
    dose = json.load(open(a.dose))["per_seq"]
    res = {"per_seq": {}, "groups": {}}
    gains = {}
    for t in a.trackers.split(","):
        r, c = per_seq(a.runs, f"{t}__off"), per_seq(a.runs, f"{t}__{a.arm}")
        gains[t] = {n: 100 * (c[n]["HOTA"] - r[n]["HOTA"]) for n in r if n in c}
    names = sorted(set.intersection(*(set(g) for g in gains.values())))
    for n in names:
        res["per_seq"][n] = {"attrs": seqs[n].attrs,
                             "median_dose": dose[n]["median"],
                             "gain": {t: gains[t][n] for t in gains}}
    from scipy.stats import spearmanr
    print(f"{'group':22s} {'n':>3s} {'dose':>6s} " +
          " ".join(f"{t[:9]:>9s}" for t in gains))
    for g, keys in GROUPS.items():
        for k in keys:
            m = [n for n in names if seqs[n].attrs.get(k, 0) == 1]
            if not m:
                continue
            row = {"n": len(m),
                   "median_dose": float(np.median([dose[n]["median"]
                                                   for n in m])),
                   "mean_gain": {t: float(np.mean([gains[t][n] for n in m]))
                                 for t in gains}}
            res["groups"][k] = row
            print(f"{g + ':' + k:22s} {len(m):3d} {row['median_dose']:6.2f} " +
                  " ".join(f"{row['mean_gain'][t]:+9.2f}" for t in gains))
    x = [dose[n]["median"] for n in names]
    res["spearman_gain_vs_median_dose"] = {}
    for t in gains:
        rho, p = spearmanr(x, [gains[t][n] for n in names])
        res["spearman_gain_vs_median_dose"][t] = {"rho": float(rho),
                                                  "p": float(p)}
        print(f"{t}: Spearman(gain, median dose) rho {rho:+.2f} p {p:.3f}")
    print("median dose over sequences:", float(np.median(x)))
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
