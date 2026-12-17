#!/usr/bin/env python3
"""Per-split statistics of the tracking benchmarks for the paper's dataset
table: sequences, frames, annotated boxes of the evaluated classes,
identities, frame sizes and median object size sqrt(w*h).

Run on 30599 after `. ./env_30599.sh`:
  python dataset_stats.py > /data/ego_uav/bench_runs/dataset_stats.json
"""
import json
from collections import Counter

import numpy as np

import bench_data

SPLITS = [("visdrone", "train"), ("visdrone", "val"),
          ("visdrone", "test-dev"), ("uavdt", "train"), ("uavdt", "test")]


def stats(dataset, split):
    seqs = bench_data.load(dataset, split)
    frames = sum(s.T for s in seqs)
    boxes = sum(len(s.gt) for s in seqs)
    ids = sum(len(np.unique(s.gt[:, 1])) for s in seqs)
    sizes = np.concatenate([
        np.sqrt((s.gt[:, 4] - s.gt[:, 2]) * (s.gt[:, 5] - s.gt[:, 3]))
        for s in seqs if len(s.gt)])
    res = Counter(f"{s.W}x{s.H}" for s in seqs)
    return {"dataset": dataset, "split": split, "sequences": len(seqs),
            "frames": int(frames), "boxes": int(boxes),
            "identities": int(ids),
            "median_box_size_px": float(np.median(sizes)),
            "resolutions": dict(res),
            "names": [s.name for s in seqs]}


def main():
    out = []
    for d, sp in SPLITS:
        try:
            out.append(stats(d, sp))
        except Exception as e:  # report and continue with the other splits
            out.append({"dataset": d, "split": sp, "error": repr(e)})
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
