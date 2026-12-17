#!/usr/bin/env python3
"""Share of the image covered by annotated objects (union of boxes per
frame, rasterised), per sequence: the 'static prior' statistic of the
paper's identifiability section.

VisDrone: all object categories 1-10 (pedestrian ... motor; 0 = ignored
region and 11 = others are excluded); UAVDT-M: all rows of *_gt_whole.txt
if present, else *_gt.txt (vehicles).

Run on 30599 after `. ./env_30599.sh`:
  python object_area.py > /data/ego_uav/bench_runs/object_area.json
"""
import glob
import json
import os

import numpy as np

import bench_data


def union_share(boxes_by_t, W, H, step=4):
    """Mean over annotated frames of the fraction of a (W/step x H/step)
    grid covered by at least one box."""
    w, h = (W + step - 1) // step, (H + step - 1) // step
    out = []
    for b in boxes_by_t.values():
        m = np.zeros((h, w), bool)
        for x1, y1, x2, y2 in b:
            m[max(0, int(y1 // step)):int(np.ceil(y2 / step)),
              max(0, int(x1 // step)):int(np.ceil(x2 / step))] = True
        out.append(m.mean())
    return float(np.mean(out)) if out else 0.0


def visdrone(split):
    root = (f"{bench_data.VISDRONE_ROOT}/VisDrone2019-VID-{split}/"
            f"VisDrone2019-VID-{split}")
    res = {}
    for s in bench_data.visdrone(split):
        a = np.loadtxt(f"{root}/annotations/{s.name}.txt", delimiter=",",
                       ndmin=2)
        a = a[(a[:, 4] > 0) & (a[:, 5] > 0) & (a[:, 7] >= 1) & (a[:, 7] <= 10)]
        by_t = {}
        for r in a:
            by_t.setdefault(int(r[0]), []).append(
                (r[2], r[3], r[2] + r[4], r[3] + r[5]))
        res[s.name] = union_share(by_t, s.W, s.H)
    return res


def uavdt(split):
    res = {}
    for s in bench_data.uavdt(split):
        base = f"{bench_data.UAVDT_OFFICIAL}/GT/{s.name}"
        p = base + "_gt_whole.txt"
        if not os.path.exists(p):
            p = base + "_gt.txt"
        a = np.loadtxt(p, delimiter=",", ndmin=2)
        by_t = {}
        for r in a:
            by_t.setdefault(int(r[0]), []).append(
                (r[2], r[3], r[2] + r[4], r[3] + r[5]))
        res[s.name] = union_share(by_t, s.W, s.H)
    return res


def main():
    out = {}
    for key, fn, split in (("visdrone_val", visdrone, "val"),
                           ("visdrone_test-dev", visdrone, "test-dev"),
                           ("uavdt_test", uavdt, "test")):
        r = fn(split)
        v = np.array(list(r.values()))
        out[key] = {"per_seq": r, "median": float(np.median(v)),
                    "min": float(v.min()), "max": float(v.max()),
                    "mean": float(v.mean())}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
