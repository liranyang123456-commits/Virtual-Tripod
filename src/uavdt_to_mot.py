#!/usr/bin/env python3
"""UAVDT (DatasetNinja / Supervisely export) -> MOTChallenge-style folders.

Input : <root>/{train,test}/img/M####_img######.jpg
        <root>/{train,test}/ann/M####_img######.jpg.json   (one per frame)
Output: <out>/{train,test}/<seq>/img1/######.jpg   (symlinks)
        <out>/{train,test}/<seq>/gt/gt.txt
            frame,id,x,y,w,h,1,cls,occ,out     (cls: 1 car, 2 truck, 3 bus,
                                                4 vehicle = unknown subtype)
        <out>/{train,test}/<seq>/seqinfo.ini
        <out>/attributes.json   sequence-level tags (weather/altitude/view)
        <out>/stats.json        per-class / per-split counts for the record

Only UAVDT-M (MOT) sequences, prefix "M", are converted; the "S" (single-
object) sequences of the same archive are skipped.
"""
import argparse
import collections
import json
import os
import re
from pathlib import Path

CLS = {"car": 1, "truck": 2, "bus": 3, "vehicle": 4}
OCC = {"no occlusion": 0, "small occlusion": 1, "medium occlusion": 2,
       "lagre occlusion": 3, "large occlusion": 3}
OUT_OF_VIEW = {"no out": 0, "small out": 1, "medium out": 2}
SEQ_TAGS = {"daylight", "night", "fog", "low alt", "medium alt", "high alt",
            "front view", "side view", "bird view", "long term"}
NAME = re.compile(r"^(M\d{4})_img(\d{6})\.jpg$")


def convert(root: Path, out: Path):
    stats = {"classes": collections.Counter(), "frames": collections.Counter(),
             "no_id": 0, "boxes": collections.Counter()}
    attrs = {}
    for split in ("train", "test"):
        ann_dir = root / split / "ann"
        img_dir = root / split / "img"
        if not ann_dir.is_dir():
            continue
        per_seq = collections.defaultdict(list)
        for fn in sorted(os.listdir(ann_dir)):
            m = NAME.match(fn[:-5]) if fn.endswith(".json") else None
            if m:
                per_seq[m.group(1)].append((int(m.group(2)), fn))
        for seq, items in sorted(per_seq.items()):
            sd = out / split / seq
            (sd / "img1").mkdir(parents=True, exist_ok=True)
            (sd / "gt").mkdir(exist_ok=True)
            rows, ign, tags, size = [], [], set(), None
            for fid, fn in sorted(items):
                a = json.load(open(ann_dir / fn))
                size = a["size"]
                for t in a.get("tags", []):
                    if t["name"] in SEQ_TAGS:
                        tags.add(t["name"])
                src = img_dir / fn[:-5]
                dst = sd / "img1" / f"{fid:06d}.jpg"
                if src.exists() and not dst.exists():
                    dst.symlink_to(src)
                for o in a["objects"]:
                    if o.get("geometryType") != "rectangle":
                        continue
                    (x1, y1), (x2, y2) = o["points"]["exterior"]
                    x1, x2 = sorted((x1, x2))
                    y1, y2 = sorted((y1, y2))
                    tid, occ, oov = None, -1, -1
                    for t in o.get("tags", []):
                        if t["name"] == "target id":
                            tid = int(t["value"])
                        elif t["name"] in OCC:
                            occ = OCC[t["name"]]
                        elif t["name"] in OUT_OF_VIEW:
                            oov = OUT_OF_VIEW[t["name"]]
                    c = CLS.get(o.get("classTitle"), 0)
                    stats["classes"][f"{split}:{o.get('classTitle')}"] += 1
                    if tid is None:                  # ignore region (no id)
                        stats["no_id"] += 1
                        stats["classes"][f"{split}:{o.get('classTitle')}"
                                         ":no_id"] += 1
                        ign.append((fid, x1, y1, x2 - x1, y2 - y1, c))
                        continue
                    rows.append((fid, tid, x1, y1, x2 - x1, y2 - y1, c, occ,
                                 oov))
            rows.sort()
            with open(sd / "gt" / "gt.txt", "w") as f:
                for r in rows:
                    f.write(f"{r[0]},{r[1]},{r[2]:.1f},{r[3]:.1f},{r[4]:.1f},"
                            f"{r[5]:.1f},1,{r[6]},{r[7]},{r[8]}\n")
            with open(sd / "gt" / "ignore.txt", "w") as f:
                for r in sorted(ign):
                    f.write(f"{r[0]},-1,{r[1]:.1f},{r[2]:.1f},{r[3]:.1f},"
                            f"{r[4]:.1f},0,{r[5]},-1,-1\n")
            n = max(fid for fid, _ in items)
            with open(sd / "seqinfo.ini", "w") as f:
                f.write(f"[Sequence]\nname={seq}\nimDir=img1\nframeRate=30\n"
                        f"seqLength={n}\nimWidth={size['width']}\n"
                        f"imHeight={size['height']}\nimExt=.jpg\n")
            attrs[seq] = {"split": split, "tags": sorted(tags),
                          "frames": len(items), "max_frame": n,
                          "boxes": len(rows), "ignore_boxes": len(ign),
                          "ids": len({r[1] for r in rows})}
            stats["frames"][split] += len(items)
            stats["boxes"][split] += len(rows)
            print(f"{split} {seq}: {len(items)} frames, {len(rows)} boxes, "
                  f"{attrs[seq]['ids']} ids, tags {sorted(tags)}", flush=True)
    json.dump(attrs, open(out / "attributes.json", "w"), indent=1)
    json.dump({k: dict(v) if isinstance(v, collections.Counter) else v
               for k, v in stats.items()}, open(out / "stats.json", "w"),
              indent=1)
    print(json.dumps({k: dict(v) if isinstance(v, collections.Counter) else v
                      for k, v in stats.items()}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    convert(Path(a.root), Path(a.out))
