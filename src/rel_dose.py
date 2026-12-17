#!/usr/bin/env python3
"""Ego-motion dose relative to object size, on both benchmarks.

r_t = d_t / s_t, with d_t the phase-correlation dose (full-resolution
px/frame) and s_t the median sqrt(w*h) of the ground-truth boxes of frame t
(sequence median where a frame has none). A displacement of a quarter of the
box size already lowers the IoU of a box with its shifted copy to 0.6.

Prints, per benchmark and tracker: Spearman correlation across sequences
between the per-sequence HOTA gain of CMC and (a) the median dose, (b) the
share of frames with r_t > 0.25; and pooled over both benchmarks the IDSW
rate (per 1000 GT boxes) with and without CMC in bins of r_t.

  python rel_dose.py --runs /data/ego_uav/bench_runs --out rel_dose.json
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

import bench_data
import bench_eval
from bench_prep import cache_dir

SETS = (("visdrone", "test-dev", "visdrone_test-dev_v11l", "cw"),
        ("uavdt", "test", "uavdt_test_v11l", "ca"))
TRACKERS = ("bytetrack", "ocsort", "botsort", "deepocsort", "hybridsort",
            "boosttrack")
EDGES = (0, 0.05, 0.1, 0.25, 0.5, np.inf)
THR = 0.25
THRS = (0.1, 0.25, 0.5)


def frame_size(seq, T):
    g = np.asarray(seq.gt, float)
    t = g[:, 0].astype(int)
    sz = np.sqrt(np.clip(g[:, 4] - g[:, 2], 0, None) *
                 np.clip(g[:, 5] - g[:, 3], 0, None))
    s = np.full(T, np.median(sz))
    for k in np.unique(t):
        if 0 <= k < T:
            s[k] = np.median(sz[t == k])
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {"thr": THR, "edges": [float(e) for e in EDGES[:-1]], "sets": {}}
    pooled = {t: {"off": np.zeros((len(EDGES) - 1, 2)),
                  "sof": np.zeros((len(EDGES) - 1, 2))} for t in TRACKERS}
    per_ds = {}
    for ds, sp, rdir, key in SETS:
        runs = Path(a.runs) / rdir
        per_ds[ds] = {t: {"off": np.zeros((len(EDGES) - 1, 2)),
                          "sof": np.zeros((len(EDGES) - 1, 2))}
                      for t in TRACKERS}
        seqs = bench_data.load(ds, sp)
        stat = {}
        for s in seqs:
            z = np.load(cache_dir(ds, sp) / "dose" / f"{s.name}.npz")
            d = np.hypot(z["vx"], z["vy"])
            r = d / frame_size(s, len(d))
            ok = np.isfinite(r)
            stat[s.name] = {"median_dose": float(np.nanmedian(d)),
                            "median_size": float(np.median(
                                frame_size(s, len(d)))),
                            "share_rel": float(np.mean(r[ok] > THR)),
                            "share": {str(h): float(np.mean(r[ok] > h))
                                      for h in THRS},
                            "r": r}
        out = {"per_seq": {n: {k: v for k, v in st.items() if k != "r"}
                           for n, st in stat.items()}, "spearman": {}}
        names = sorted(stat)
        print(f"{ds}: median over sequences of share(r>{THR}) "
              f"{np.median([stat[n]['share_rel'] for n in names]):.3f}; "
              f"median object size "
              f"{np.median([stat[n]['median_size'] for n in names]):.1f} px")
        for t in TRACKERS:
            sm = {}
            for arm in ("off", "sof"):
                sm[arm] = json.load(open(runs / f"{t}__{arm}" /
                                         "summary.json"))[key]["per_seq"]
            g = [100 * (sm["sof"][n]["HOTA"] - sm["off"][n]["HOTA"])
                 for n in names]
            r1 = spearmanr([stat[n]["median_dose"] for n in names], g)
            r2 = spearmanr([stat[n]["share_rel"] for n in names], g)
            out["spearman"][t] = {"median_dose": [float(r1[0]), float(r1[1])],
                                  "share_rel": [float(r2[0]), float(r2[1])]}
            for h in THRS:
                rh = spearmanr([stat[n]["share"][str(h)] for n in names], g)
                out["spearman"][t][f"share_{h}"] = [float(rh[0]),
                                                    float(rh[1])]
            print(f"  {t:11s} rho(gain, median dose) {r1[0]:+.2f} "
                  f"(p {r1[1]:.3f})   rho(gain, share r>{THR}) "
                  f"{r2[0]:+.2f} (p {r2[1]:.3f})   other thresholds " +
                  " ".join(f"{h}:{out['spearman'][t][f'share_{h}'][0]:+.2f}"
                           f"(p {out['spearman'][t][f'share_{h}'][1]:.3f})"
                           for h in THRS if h != THR))
            for arm in ("off", "sof"):
                for n in names:
                    with open(runs / f"{t}__{arm}" / f"{n}.pkl", "rb") as f:
                        e = bench_eval.frame_events(pickle.load(f)[key])
                    rr = stat[n]["r"][:len(e)]
                    b = np.digitize(np.nan_to_num(rr, nan=-1), EDGES) - 1
                    for k in range(len(EDGES) - 1):
                        m = b == k
                        pooled[t][arm][k] += [e[m, 3].sum(), e[m, 4].sum()]
                        per_ds[ds][t][arm][k] += [e[m, 3].sum(),
                                                  e[m, 4].sum()]
        res["sets"][ds] = out
    def rates(acc):
        return 1000 * acc[:, 0] / np.maximum(acc[:, 1], 1)

    for ds in per_ds:
        print(f"{ds}: IDSW per 1000 GT boxes by r_t bin (none -> CMC)")
        res["sets"][ds]["bins"] = {}
        for t in TRACKERS:
            o, c = per_ds[ds][t]["off"], per_ds[ds][t]["sof"]
            res["sets"][ds]["bins"][t] = {"off": rates(o).tolist(),
                                          "sof": rates(c).tolist(),
                                          "gt": o[:, 1].tolist()}
            print(f"  {t:11s} " + " ".join(
                f"{x:5.1f}->{y:5.1f}" for x, y in zip(rates(o), rates(c))))
        print("  GT boxes per bin",
              per_ds[ds][TRACKERS[0]]["off"][:, 1].astype(int).tolist())
    print("pooled over both benchmarks: IDSW per 1000 GT boxes by r_t bin")
    print("  bins " + " ".join(f"[{EDGES[k]:g},{EDGES[k + 1]:g})"
                               for k in range(len(EDGES) - 1)))
    res["pooled"] = {}
    for t in TRACKERS:
        o, c = pooled[t]["off"], pooled[t]["sof"]
        ro = 1000 * o[:, 0] / np.maximum(o[:, 1], 1)
        rc = 1000 * c[:, 0] / np.maximum(c[:, 1], 1)
        res["pooled"][t] = {"off": ro.tolist(), "sof": rc.tolist(),
                            "gt": o[:, 1].tolist()}
        print(f"  {t:11s} " + " ".join(f"{x:5.1f}->{y:5.1f}"
                                       for x, y in zip(ro, rc)))
    print("  GT boxes per bin", pooled[TRACKERS[0]]["off"][:, 1].astype(int)
          .tolist())
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
