#!/usr/bin/env python3
"""Slim down full VGGT dumps into the release-format pseudo-GT files.

Full dumps (vggt_dump.py) contain world_points, depth maps, camera
params and confidences for every view -> ~330 MB per sequence.  The
release format keeps, per view: file name, R (3x3, w2c), t (3,),
focal, and the per-view camera-confidence scalars needed for
confidence layering.  Output ~ a few hundred KB per sequence.

Usage: slim_poses.py <poses_dir> [out_dir]
"""
import glob
import json
import sys
from pathlib import Path


def slim_file(src, dst):
    r = json.load(open(src))
    views = []
    for v in r.get("views", []):
        sv = {"file": v.get("file"),
              "R": v.get("R"), "t": v.get("t"),
              "focal": v.get("focal")}
        for k in v:
            if "conf" in k.lower():
                sv[k] = v[k]
        views.append(sv)
    out = {"format": "vggt-pseudogt-v2",
           "seq": r.get("seq", Path(src).stem.replace("_poses", "")),
           "num_views": r.get("num_views", len(views)),
           "note": "camera poses from VGGT-1B (inputs in [0,1], v2); w2c "
                   "convention; validated on Mid-Air ground truth: median "
                   "relative-rotation error 0.16-0.43 deg over all view pairs, "
                   "0.04-0.05 deg between consecutive views",
           "views": views}
    Path(dst).write_text(json.dumps(out))
    return len(views)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "/data/ego_uav/poses_all"
    dst = sys.argv[2] if len(sys.argv) > 2 else src + "_slim"
    Path(dst).mkdir(parents=True, exist_ok=True)
    n = 0
    for f in sorted(glob.glob(f"{src}/*_poses.json")):
        v = slim_file(f, f"{dst}/{Path(f).stem.replace('_poses', '')}"
                           "_pseudogt.json")
        n += v
        print(f"{Path(f).stem}: {v} views -> slim")
    print(f"total {n} views slimmed into {dst}")


if __name__ == "__main__":
    main()
