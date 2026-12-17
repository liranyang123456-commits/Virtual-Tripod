#!/usr/bin/env python3
"""Build a YOLO detection dataset from the converted UAVDT-M train split.

Labels come from the DatasetNinja export (car / truck / bus per box); the
official MOT GT has no categories.  Every 2nd frame of 26 train sequences
is used for training, 4 held-out train sequences for validation, so the
20 test sequences are never seen during detector training or selection.
"""
import glob
import os
import random

ROOT = "/data/ego_uav/uavdt_mot/train"
OUT = "/data/ego_uav/uavdt_yolo"
NAMES = {1: 0, 2: 1, 3: 2}          # car truck bus -> yolo 0..2

seqs = sorted(os.path.basename(p) for p in glob.glob(f"{ROOT}/M*"))
random.Random(0).shuffle(seqs)
val = set(seqs[:4])
print("val sequences:", sorted(val))
for split in ("train", "val"):
    os.makedirs(f"{OUT}/images/{split}", exist_ok=True)
    os.makedirs(f"{OUT}/labels/{split}", exist_ok=True)
n = {"train": 0, "val": 0}
for s in seqs:
    split = "val" if s in val else "train"
    rows = {}
    for ln in open(f"{ROOT}/{s}/gt/gt.txt"):
        f, _id, x, y, w, h, _c, cls, _o, _v = ln.strip().split(",")
        rows.setdefault(int(f), []).append((int(cls), float(x), float(y),
                                            float(w), float(h)))
    # per-sequence size (M0901 is 960x540, all others 1024x540); v1 of this
    # script hard-coded 1024 and mislabelled M0901 (validation only)
    ini = dict(ln.strip().split("=", 1) for ln in
               open(f"{ROOT}/{s}/seqinfo.ini") if "=" in ln)
    W, H = int(ini["imWidth"]), int(ini["imHeight"])
    for img in sorted(glob.glob(f"{ROOT}/{s}/img1/*.jpg")):
        fid = int(os.path.basename(img)[:-4])
        if split == "train" and fid % 2 == 0:
            continue
        stem = f"{s}_{fid:06d}"
        dst = f"{OUT}/images/{split}/{stem}.jpg"
        if not os.path.exists(dst):
            os.symlink(os.path.realpath(img), dst)
        with open(f"{OUT}/labels/{split}/{stem}.txt", "w") as fo:
            for cls, x, y, w, h in rows.get(fid, []):
                if cls not in NAMES or w <= 1 or h <= 1:
                    continue
                cx, cy = (x + w / 2) / W, (y + h / 2) / H
                fo.write(f"{NAMES[cls]} {cx:.6f} {cy:.6f} {w / W:.6f} "
                         f"{h / H:.6f}\n")
        n[split] += 1
print(n)
with open(f"{OUT}/uavdt.yaml", "w") as f:
    f.write(f"path: {OUT}\ntrain: images/train\nval: images/val\n"
            "names:\n  0: car\n  1: truck\n  2: bus\n")
