"""Experiment C final figure: raw vs GT-compensation, grouped by scene family."""
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = json.load(open("/data/work/expC_results.json"))
fig, ax = plt.subplots(figsize=(10, 4.8))
xs = np.arange(len(R))
raw = [np.nanmedian(np.nan_to_num(r["iou_raw"][-10:], nan=0)) for r in R]
comp = [np.nanmedian(np.nan_to_num(r["iou_comp"][-10:], nan=0)) for r in R]
dose = [r["dose"] for r in R]
labels = [f'{r["scene"][:3]}/{r["traj"][-4:]}\n{r["dose"]:.2f}' for r in R]
ax.bar(xs - 0.2, raw, 0.38, label="raw (Exp A)", color="tab:gray")
ax.bar(xs + 0.2, comp, 0.38, label="GT-pose stabilized", color="tab:blue")
for i, (a, b) in enumerate(zip(raw, comp)):
    d = b - a
    ax.text(i, max(a, b) + 0.03, f"{d:+.2f}", ha="center",
            fontsize=8, color="green" if d > 0.01 else
            ("red" if d < -0.01 else "gray"))
ax.set_xticks(xs)
ax.set_xticklabels(labels, fontsize=7.5)
ax.set_ylabel("SAM2 IoU (last10 median)")
ax.set_ylim(0, 1.1)
ple = [b - a for r, a, b in zip(R, raw, comp)
       if r["scene"] in ("spring", "fall", "winter")]
kite = [b - a for r, a, b in zip(R, raw, comp)
        if r["scene"] not in ("spring", "fall", "winter")]
ax.set_title(f"Raw vs GT-pose compensation  |  PLE Δ mean {np.mean(ple):+.3f} (n={len(ple)})  "
             f"Kite Δ mean {np.mean(kite):+.3f} (n={len(kite)})")
ax.legend(); ax.grid(alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig("/tmp/expC_fig.png", dpi=140)
print("PLE deltas:", [round(x, 3) for x in ple])
print("Kite deltas:", [round(x, 3) for x in kite])
