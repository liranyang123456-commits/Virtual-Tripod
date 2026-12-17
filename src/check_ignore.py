#!/usr/bin/env python3
"""Compare box-local vs dense ignore filtering, and stored vs fresh eval."""
import pickle
import sys
import numpy as np
import bench_data
import bench_eval as be

name = sys.argv[1] if len(sys.argv) > 1 else "uav0000086_00000_v"
seq = [s for s in bench_data.load("visdrone", "val") if s.name == name][0]
p = np.loadtxt(f"bench_runs/visdrone_val_v8n/bytetrack__off/{name}.txt",
               delimiter=",")
pred = np.stack([p[:, 0] - 1, p[:, 1], p[:, 2], p[:, 3], p[:, 2] + p[:, 4],
                 p[:, 3] + p[:, 5], p[:, 7]], 1)
ign = {}
for r in seq.ign:
    ign.setdefault(int(r[0]), []).append(r[1:5])
nd = tot = 0
ex = None
for rows, lab in ((seq.gt, "gt"), (pred, "pred")):
    for t in np.unique(rows[:, 0]).astype(int):
        if t not in ign:
            continue
        b = rows[rows[:, 0] == t, 2:6]
        k1 = be.ignore_keep(b, ign[t], seq.W, seq.H)
        k2 = be._ignore_keep_dense(b, ign[t], seq.W, seq.H)
        tot += len(b)
        d = k1 != k2
        nd += int(d.sum())
        if d.any() and ex is None:
            ex = (lab, t, b[d][0].tolist(), bool(k1[d][0]), bool(k2[d][0]))
print("boxes checked", tot, "disagreements", nd, "example", ex, flush=True)
old = pickle.load(open(f"bench_runs/visdrone_val_v8n/bytetrack__off/{name}.pkl",
                       "rb"))["cw"]
new = be.eval_sequence(seq.gt, seq.ign, pred, seq.T, seq.W, seq.H,
                       seq.classes)
so = be.summary(be.combine({"a": old}, "det"))
sn = be.summary(be.combine({"a": new}, "det"))
print("stored HOTA %.4f FP %d FN %d | fresh HOTA %.4f FP %d FN %d" % (
    so["HOTA"], so["FP"], so["FN"], sn["HOTA"], sn["FP"], sn["FN"]))
