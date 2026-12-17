#!/usr/bin/env python3
"""Release packaging for the VisDrone VGGT camera poses (v2, 2026-12-16).

Collects the per-sequence slim files into one release bundle with a
manifest (view counts, frame coverage, checksums) and prints the aggregate
statistics quoted in the paper's resource section.

v2 replaces v1, whose inputs had been ImageNet-normalised before VGGT,
which normalises them again internally (see the paper). v1 is not
released.

  python package_pseudogt.py --src /data/ego_uav/pseudogt_v2 \
      --out /data/ego_uav/release_v2
"""
import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np


def frame_index(path):
    return int(os.path.splitext(os.path.basename(path))[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/data/ego_uav/pseudogt_v2")
    ap.add_argument("--out", default="/data/ego_uav/release_v2")
    a = ap.parse_args()
    files = sorted(Path(a.src).glob("*_pseudogt.json"))
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    (out / "poses").mkdir(parents=True)
    manifest = {
        "format": "vggt-pseudogt-v2",
        "dataset": "VisDrone2019-VID (train + val + test-dev)",
        "num_sequences": len(files),
        "convention": "world-to-camera (OpenCV axes), per view R (3x3) "
                      "and t (3); one arbitrary world frame and scale per "
                      "sequence",
        "views": "every 2nd frame from the first frame, at most 64 views "
                 "per sequence (covers the first 2*64-1 frames)",
        "model": "VGGT-1B, 518-px inputs scaled to [0, 1]",
        "accuracy": "validated on native Mid-Air trajectories: median "
                    "relative-rotation error 0.16-0.43 deg over all view "
                    "pairs, 0.04-0.05 deg between consecutive views",
        "sequences": [],
    }
    total, per, cover = 0, [], []
    for f in files:
        r = json.load(open(f))
        views = r.get("views", [])
        idx = [frame_index(v["file"]) for v in views]
        total += len(views)
        per.append(len(views))
        cover.append(max(idx) - min(idx) + 1 if idx else 0)
        dst = out / "poses" / f.name
        shutil.copy2(f, dst)
        manifest["sequences"].append({
            "seq": r["seq"], "views": len(views),
            "first_frame": min(idx) if idx else None,
            "last_frame": max(idx) if idx else None,
            "sha256": hashlib.sha256(dst.read_bytes()).hexdigest()})
    manifest["total_views"] = total
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    with open(out / "SHA256SUMS", "w") as fh:
        for s in manifest["sequences"]:
            fh.write(f"{s['sha256']}  poses/{s['seq']}_pseudogt.json\n")
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"sequences {len(files)}, views {total}; views/seq min {min(per)} "
          f"median {int(np.median(per))} max {max(per)}; frames covered "
          f"median {int(np.median(cover))} (max {max(cover)}); bundle "
          f"{size / 1e6:.1f} MB at {out}")


if __name__ == "__main__":
    main()
