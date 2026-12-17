#!/usr/bin/env python3
"""Merge per-sequence pose files into one multi-sequence pseudo-GT json
consumable by exp_e2_v3.py (it keys views by basename of file path).

Usage: merge_poses.py <poses_dir> <out>
"""
import glob
import json
import sys
from pathlib import Path

src, out = sys.argv[1], sys.argv[2]
views = []
hw = None
seqs = []
for f in sorted(glob.glob(f"{src}/*_poses.json")):
    r = json.load(open(f))
    hw = hw or r.get("hw")
    n = 0
    for v in r.get("views", []):
        v = dict(v)
        v["file"] = f"{Path(f).stem}/{v['file']}"
        views.append(v)
        n += 1
    seqs.append({"seq": Path(f).stem.replace("_poses", ""), "views": n})
json.dump({"hw": hw or [280, 518], "views": views,
           "sequences": seqs,
           "note": "merged VisDrone pseudo-GT (VGGT); file = <seq>/<frame>.jpg"},
          open(out, "w"))
print(f"{len(views)} views from {len(seqs)} sequences -> {out}")
