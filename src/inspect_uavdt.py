#!/usr/bin/env python3
"""Inspect the UAVDT Supervisely-format annotations for MOT viability.

Answers: (1) do objects carry track IDs? (2) class set? (3) frames per
sequence and sequence list? (4) occlusion flags?
"""
import glob
import json
import sys
from collections import Counter

root = sys.argv[1] if len(sys.argv) > 1 else \
    "/data/ego_uav/uavdt/test/ann"

files = sorted(glob.glob(f"{root}/*.json"))
print(f"annotation files: {len(files)}")
ids = Counter()
classes = Counter()
keys_union = Counter()
n_obj_total = 0
for f in files[:4000]:
    d = json.load(open(f))
    keys_union.update(d.keys())
    for o in d.get("objects", []):
        n_obj_total += 1
        ids[o.get("id", o.get("trackId", "?"))] += 1
        classes[o.get("classTitle",
                      o.get("label", "?"))] += 1
        keys_union.update("obj." + k for k in o)
print("doc keys:", dict(keys_union.most_common(12)))
print("unique track ids (first 4000 files):", len(ids))
print("top ids:", ids.most_common(6))
print("classes:", dict(classes.most_common(8)))
print("total objects in first 4000 files:", n_obj_total)
# sequence frame counts
seqs = Counter()
for f in files:
    name = f.split("/")[-1]
    seqs[name.split("_img")[0]] += 1
print("sequences:", len(seqs), "frames/seq (min/median/max):",
      min(seqs.values()),
      sorted(seqs.values())[len(seqs) // 2],
      max(seqs.values()))
print("seq list:", sorted(seqs)[:30])
