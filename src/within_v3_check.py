#!/usr/bin/env python3
"""Definitive within-clip dose statistics on the v3 full-scale data.

Validity (used consistently in the paper text and Fig. 1): a clip is
valid if it has >= 10 finite IoU entries (SAM2 produced trackable
output).  Fixed-effects slope is pooled OLS on within-clip demeaned
data; partial correlation controls for the frame trend.
"""
import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_EXPA = (
    _ROOT / "figdata" / "expA_results_v3.json"
    if (_ROOT / "figdata" / "expA_results_v3.json").exists()
    else _ROOT / "results" / "expA_results_v3.json"
)
R = json.load(open(sys.argv[1] if len(sys.argv) > 1 else _DEFAULT_EXPA, encoding="utf-8"))

valid = [r for r in R
         if np.isfinite(np.asarray(r["ious"], float)).sum() >= 10]
print(f"clips={len(R)}  valid(>=10 finite IoU)={len(valid)}")

Xd, Xy, pcs = [], [], []
for r in valid:
    d = np.asarray(r["dose_per_frame"], float)
    y = np.asarray(r["ious"], float)
    t = np.arange(len(y), dtype=float)
    m = np.isfinite(d) & np.isfinite(y)
    d, y, t = d[m], y[m], t[m]
    keep = t >= 5
    d, y, t = d[keep], y[keep], t[keep]

    def resid(v, controls):
        X = np.column_stack([np.ones(len(v))] + list(controls))
        beta, *_ = np.linalg.lstsq(X, v, rcond=None)
        return v - X @ beta

    rd = resid(d, [t])
    ry = resid(y, [t])
    if rd.std() > 1e-6 and ry.std() > 1e-6:
        pcs.append(float(np.corrcoef(rd, ry)[0, 1]))
    Xd.append(d - d.mean())
    Xy.append(y - y.mean())
Xd = np.concatenate(Xd)
Xy = np.concatenate(Xy)
beta = np.dot(Xd, Xy) / np.dot(Xd, Xd)
pcs = np.array(pcs)
print(f"fixed-effects slope: dIoU per +1 rad/s = {beta:.3f}")
print(f"within-clip partial corr: mean {pcs.mean():+.3f}  "
      f"neg {int((pcs < 0).sum())}/{len(pcs)} ({100 * (pcs < 0).mean():.0f}%)")
x = np.array([float(r["dose_median"]) for r in valid])
yv = np.array([float(np.nanmedian(np.asarray(r["ious"], float)[-10:]))
               for r in valid])
m = np.isfinite(yv)
print(f"cross-trajectory r={np.corrcoef(x[m], yv[m])[0, 1]:+.3f}")
