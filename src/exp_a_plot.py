"""Experiment A analysis + first core figure: SAM2 IoU vs GT ego dose."""
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = json.load(open("/data/work/expA_results.json"))

def med(r):
    v = np.nan_to_num(np.array(r["ious"][-10:], dtype=float), nan=0.0)
    return float(np.median(v))

def fam_key(r):
    scene_fam = "K" if r["scene"] in ("cloudy", "sunny", "foggy", "sunset") else "P"
    num = int(r["traj"].split("_")[1])
    return (scene_fam, num % 1000 // 10)

by_fam = {}
for r in R:
    by_fam.setdefault(fam_key(r), []).append(r)
fail_keys, ok = [], []
for k, rs in by_fam.items():
    if all(med(x) < 0.05 for x in rs):
        fail_keys.append(k)
    else:
        ok.extend(rs)
print("systematic-failure families:", sorted(fail_keys), "| valid:", len(ok))

fam = {"0": "traj-0", "1": "traj-1", "2": "traj-2", "3": "traj-3",
       "7": "traj-3b", "8": "traj-2b"}
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

# left: scatter dose vs last10 IoU (valid), failures marked at 0
for r in ok:
    c = "tab:blue" if fam_key(r)[0] == "K" else "tab:orange"
    axes[0].scatter(r["dose_median"], med(r), c=c, s=60, alpha=0.85, zorder=3)
fails = [x for k in fail_keys for x in by_fam[k]]
axes[0].scatter([r["dose_median"] for r in fails], [0.0] * len(fails),
                marker="x", c="red", s=50,
                label="GT-tracking failure (excl.)", zorder=2)
ok_d = np.array([r["dose_median"] for r in ok])
ok_y = np.array([med(r) for r in ok])
z = np.polyfit(ok_d, ok_y, 1)
xs = np.linspace(ok_d.min(), ok_d.max(), 50)
axes[0].plot(xs, np.polyval(z, xs), "k--", lw=1.5,
             label=f"fit: {z[0]:.2f}·x+{z[1]:.2f}")
r_corr = np.corrcoef(ok_d, ok_y)[0, 1]
axes[0].set_xlabel("GT |angular velocity| median (rad/s)")
axes[0].set_ylabel("SAM2 IoU (last 10 frames, median)")
axes[0].set_title(f"Dose-response: r = {r_corr:.2f}  (n={len(ok)})")
axes[0].legend(); axes[0].grid(alpha=0.3)

# right: within-trajectory IoU curves, colored by dose
cmap = plt.cm.viridis
dmin, dmax = ok_d.min(), ok_d.max()
for r in ok:
    ious = np.array(r["ious"], dtype=float)
    col = cmap((r["dose_median"] - dmin) / (dmax - dmin))
    axes[1].plot(np.arange(len(ious)), np.nan_to_num(ious, nan=0),
                 color=col, alpha=0.8, lw=1.2)
sm = plt.cm.ScalarMappable(cmap=cmap,
                           norm=plt.Normalize(vmin=dmin, vmax=dmax))
plt.colorbar(sm, ax=axes[1], label="dose (rad/s)")
axes[1].set_xlabel("frame index in clip")
axes[1].set_ylabel("IoU vs GT")
axes[1].set_title("Per-clip IoU decay (color = dose)")
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("/tmp/expA_fig1.png", dpi=140)
print("fig saved; corr =", round(r_corr, 3),
      "| mean IoU low(<0.1) =", round(ok_y[ok_d < 0.1].mean(), 3),
      "| high(>0.3) =", round(ok_y[ok_d > 0.3].mean(), 3))
