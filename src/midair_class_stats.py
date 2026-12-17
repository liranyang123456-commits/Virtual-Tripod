#!/usr/bin/env python3
"""Mid-Air semantic-class pixel statistics for the Virtual-Tripod claim.

Samples segmentation PNGs per scene family x weather, reports the pixel
share of every class, using the dataset's own class-name tables.
"""
import glob
import json
import os
import sys

import cv2
import numpy as np

ROOT = "/data/datasets/midair"


def class_names(fam_dir):
    """Mid-Air ships a semantic-class table as CSV/text per scene family."""
    for pat in ("**/semantic_segmentation*.*", "**/semantic*class*.*",
                "**/*class*.*txt", "**/*label*.*txt", "**/README*",
                "**/conditions*.*"):
        for f in glob.glob(os.path.join(fam_dir, pat), recursive=True)[:3]:
            if os.path.isfile(f) and os.path.getsize(f) < 20000:
                print(f"--- {f}")
                print(open(f, errors="replace").read()[:1500])


def main():
    fams = sorted(d for d in glob.glob(f"{ROOT}/*") if os.path.isdir(d))
    out = {}
    for fam in fams:
        if "training" not in fam:
            continue
        print(f"\n===== {os.path.basename(fam)}")
        class_names(fam)
        weathers = sorted(d for d in glob.glob(f"{fam}/*") if os.path.isdir(d))
        for w in weathers:
            trajs = sorted(glob.glob(f"{w}/segmentation/trajectory_*"))
            frames = []
            for t in trajs:
                fs = sorted(glob.glob(f"{t}/*.PNG"))
                frames += fs[::max(1, len(fs) // 6)][:6]
            if not frames:
                continue
            acc = None
            for f in frames:
                m = cv2.imread(f, cv2.IMREAD_UNCHANGED)
                if m is None:
                    continue
                if m.ndim == 3:
                    m = m[..., 0]
                h = np.bincount(m.ravel(), minlength=256).astype(np.float64)
                acc = h if acc is None else acc + h
            if acc is None:
                continue
            share = acc / acc.sum()
            top = [(int(i), float(share[i])) for i in np.argsort(-share)
                   if share[i] > 0.001][:20]
            key = f"{os.path.basename(fam)}/{os.path.basename(w)}"
            out[key] = {"n_frames": len(frames), "classes": top}
            print(f"{key}: {len(frames)} frames")
            print("   " + "  ".join(f"c{i}:{100 * s:.1f}%" for i, s in top))
            print(f"   unique raw values sample: {np.unique(m)[:40].tolist()}")
    json.dump(out, open("/data/work/midair_class_share.json", "w"), indent=1)
    print("saved /data/work/midair_class_share.json")


if __name__ == "__main__":
    sys.exit(main())
