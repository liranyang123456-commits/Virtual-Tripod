"""Within-clip dose analysis: fixed-effects panel IoU_it = a_i + b*dose_it + c*t."""
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = json.load(open("/data/work/expA_results.json"))

def fam_key(r):
    f = "K" if r["scene"] in ("cloudy", "sunny", "foggy", "sunset") else "P"
    return (f, int(r["traj"].split("_")[1]) % 1000 // 10)

by_fam = {}
for r in R:
    by_fam.setdefault(fam_key(r), []).append(r)

def med(r):
    v = np.nan_to_num(np.array(r["ious"][-10:], dtype=float), nan=0.0)
    return float(np.median(v))

fail_keys = [k for k, rs in by_fam.items() if all(med(x) < 0.05 for x in rs)]
ok = [x for k, rs in by_fam.items() if k not in fail_keys for x in rs]

# pooled OLS with clip fixed effects (demean within clip)
rows = []
per_clip = []
for r in ok:
    d = np.array(r["dose_per_frame"], dtype=float)
    y = np.nan_to_num(np.array(r["ious"], dtype=float), nan=0.0)
    t = np.arange(len(y), dtype=float)
    keep = slice(5, None)  # skip init frames
    d, y, t = d[keep], y[keep], t[keep]
    # within-clip partial corr of dose vs IoU, controlling t
    def resid(v, controls):
        X = np.column_stack([np.ones(len(v))] + list(controls))
        beta, *_ = np.linalg.lstsq(X, v, rcond=None)
        return v - X @ beta
    rd = resid(d, [t])
    ry = resid(y, [t])
    if rd.std() > 1e-6 and ry.std() > 1e-6:
        pc = float(np.corrcoef(rd, ry)[0, 1])
        per_clip.append((pc, r["dose_median"], fam_key(r), r["scene"], r["traj"]))
    dm = d - d.mean()
    rows.append((dm, y - y.mean(), t - t.mean()))

pcs = np.array([p[0] for p in per_clip])
print(f"within-clip partial corr (dose vs IoU | frame trend): "
      f"mean {pcs.mean():.3f}, median {np.median(pcs):.3f}, "
      f"n_neg={(pcs<0).sum()}/{len(pcs)}")

X = np.zeros((0, 3)); Y = np.zeros(0)
for dm, ym, tm in rows:
    X = np.vstack([X, np.column_stack([dm, tm, np.ones_like(dm)])])
    Y = np.concatenate([Y, ym])
beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
print(f"pooled fixed-effects slope: dIoU per +1 rad/s = {beta[0]:.3f}")

# figure: per-clip partial corr distribution + Kite cross-family bars
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
axes[0].hist(pcs, bins=12, color="tab:blue", alpha=0.8)
axes[0].axvline(0, c="k", lw=1)
axes[0].axvline(pcs.mean(), c="r", ls="--",
                label=f"mean={pcs.mean():.2f}")
axes[0].set_xlabel("within-clip partial corr(dose, IoU | trend)")
axes[0].set_title(f"Dose effect within clips (n={len(pcs)})")
axes[0].legend(); axes[0].grid(alpha=0.3)

import collections
groups = collections.defaultdict(list)
for pc, dose, fam, scene, traj in per_clip:
    groups[(fam, round(dose, 2))].append(pc)
keys = sorted(groups)
axes[1].bar(range(len(keys)),
            [np.mean(groups[k]) for k in keys], color="tab:green", alpha=0.85)
axes[1].set_xticks(range(len(keys)))
axes[1].set_xticklabels([f"{k[0][0]}:{k[1]}" for k in keys], rotation=45)
axes[1].axhline(0, c="k", lw=1)
axes[1].set_ylabel("mean partial corr")
axes[1].set_title("Dose effect by trajectory family:dose")
axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig("/tmp/expA_fig2.png", dpi=140)
print("fig2 saved")
for k in keys:
    print(f"  {k}: n={len(groups[k])}, mean_pc={np.mean(groups[k]):.3f}")
