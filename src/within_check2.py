#!/usr/bin/env python3
"""Faithfulness check: run the identical tracked-clip estimator on BOTH
the old pilot file (expA_results.json, source of the paper's -0.148)
and the v3 full-scale file.  Usage: within_check2.py <json>"""
import json
import sys

import numpy as np

R = json.load(open(sys.argv[1]))


def med(r):
    v = np.asarray(r["ious"], float)[-10:]
    v = v[np.isfinite(v)]
    return float(np.median(v)) if len(v) else 0.0


tracked = [r for r in R if med(r) >= 0.05]
Xd, Xy, pcs = [], [], []
for r in tracked:
    d = np.asarray(r["dose_per_frame"], float)
    y = np.asarray(r["ious"], float)
    t = np.arange(len(y), dtype=float)
    m = np.isfinite(d) & np.isfinite(y)
    d, y, t = d[m], y[m], t[m]
    k = t >= 5
    d, y, t = d[k], y[k], t[k]

    def resid(v, ctr):
        X = np.column_stack([np.ones(len(v))] + ctr)
        b, *_ = np.linalg.lstsq(X, v, rcond=None)
        return v - X @ b

    rd, ry = resid(d, [t]), resid(y, [t])
    if rd.std() > 1e-6 and ry.std() > 1e-6:
        pcs.append(float(np.corrcoef(rd, ry)[0, 1]))
    Xd.append(d - d.mean())
    Xy.append(y - y.mean())
Xd = np.concatenate(Xd)
Xy = np.concatenate(Xy)
beta = np.dot(Xd, Xy) / np.dot(Xd, Xd)
pcs = np.array(pcs)
x = np.array([float(r["dose_median"]) for r in tracked])
yv = np.array([med(r) for r in tracked])
print(f"{sys.argv[1]}: clips={len(R)} tracked={len(tracked)} "
      f"slope={beta:.3f} pc_neg={int((pcs < 0).sum())}/{len(pcs)} "
      f"pc_mean={pcs.mean():+.3f} cross_r={np.corrcoef(x, yv)[0, 1]:+.3f}")
