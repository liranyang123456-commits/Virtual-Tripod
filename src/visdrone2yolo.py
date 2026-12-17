#!/usr/bin/env python3
"""VisDrone2019-VID -> YOLO detection format converter.

Walks VisDrone2019-VID-{split}/sequences/* and annotations/*, emits:
  out_dir/images/{split}/<seq>/<frame>.jpg   (symlink or copy)
  out_dir/labels/{split}/<seq>/<frame>.txt   (YOLO cls cx cy w h, normalized)
  out_dir/visdrone_vid.yaml                  (ultralytics dataset config)

VisDrone line format (VID):
  frame_id,target_id,x,y,w,h,score,category,truncation,occlusion
Category map (official 1-10 kept, 0 ignored-region and 11 others dropped):
  1 pedestrian, 2 people, 3 bicycle, 4 car, 5 van, 6 truck,
  7 tricycle, 8 awning-tricycle, 9 bus, 10 motor  ->  YOLO ids 0..9
"""
import argparse
import shutil
from pathlib import Path

CAT2YOLO = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 6, 8: 7, 9: 8, 10: 9}
NAMES = ["pedestrian", "people", "bicycle", "car", "van",
         "truck", "tricycle", "awning-tricycle", "bus", "motor"]


def convert_split(src: Path, split: str, out: Path, copy: bool):
    seq_dir = src / "sequences"
    ann_dir = src / "annotations"
    n_img, n_lbl, n_box = 0, 0, 0
    out_img = out / "images" / split
    out_lbl = out / "labels" / split
    for seq in sorted(p.name for p in seq_dir.iterdir() if p.is_dir()):
        ann_file = ann_dir / f"{seq}.txt"
        frames_by_id = {}
        for line in ann_file.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            f = line.split(",")
            if len(f) < 8:
                continue
            fid, _tid, x, y, w, h, score = (int(f[0]), int(f[1]), float(f[2]),
                                            float(f[3]), float(f[4]), float(f[5]),
                                            float(f[6]))
            cat = int(f[7])
            if cat not in CAT2YOLO or score == 0:
                continue
            if w <= 0 or h <= 0:
                continue
            frames_by_id.setdefault(fid, []).append(
                (CAT2YOLO[cat], x, y, w, h))
        for frame_path in sorted((seq_dir / seq).glob("*.jpg")):
            fid = int(frame_path.stem)
            if fid not in frames_by_id:
                continue  # skip empty frames for training; val eval keeps all
            dst_dir_img = out_img / seq
            dst_dir_lbl = out_lbl / seq
            dst_dir_img.mkdir(parents=True, exist_ok=True)
            dst_dir_lbl.mkdir(parents=True, exist_ok=True)
            dst_img = dst_dir_img / frame_path.name
            if copy:
                if not dst_img.exists():
                    shutil.copy2(frame_path, dst_img)
            else:
                if not dst_img.exists():
                    try:
                        dst_img.symlink_to(frame_path)
                    except OSError:
                        shutil.copy2(frame_path, dst_img)
            W = H = None
            # image size from first frame via PIL-less fallback: read header
            with open(frame_path, "rb") as fh:
                fh.read(2)
                while True:
                    marker = fh.read(2)
                    if marker[0] != 0xFF:
                        break
                    if marker[1] in (0xC0, 0xC1, 0xC2):
                        fh.read(3)
                        h8 = fh.read(2); w8 = fh.read(2)
                        H = int.from_bytes(h8, "big"); W = int.from_bytes(w8, "big")
                        break
                    else:
                        seglen = int.from_bytes(fh.read(2), "big")
                        fh.read(seglen - 2)
            if W is None:
                continue
            lines = []
            for cls, x, y, w, h in frames_by_id[fid]:
                cx, cy = x + w / 2, y + h / 2
                lines.append(f"{cls} {cx / W:.6f} {cy / H:.6f} "
                             f"{w / W:.6f} {h / H:.6f}")
            (dst_dir_lbl / (frame_path.stem + ".txt")).write_text(
                "\n".join(lines))
            n_img += 1
            n_lbl += 1
            n_box += len(lines)
    print(f"[{split}] images={n_img} labels={n_lbl} boxes={n_box}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="dir containing "
                    "VisDrone2019-VID-train/ and VisDrone2019-VID-val/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--copy", action="store_true",
                    help="copy images instead of symlink")
    args = ap.parse_args()
    src, out = Path(args.src), Path(args.out)
    for split in ("train", "val"):
        convert_split(src / f"VisDrone2019-VID-{split}", split, out, args.copy)
    yaml = f"""path: {out.resolve()}
train: images/train
val: images/val
names:
  0: {NAMES[0]}
  1: {NAMES[1]}
  2: {NAMES[2]}
  3: {NAMES[3]}
  4: {NAMES[4]}
  5: {NAMES[5]}
  6: {NAMES[6]}
  7: {NAMES[7]}
  8: {NAMES[8]}
  9: {NAMES[9]}
"""
    (out / "visdrone_vid.yaml").write_text(yaml)
    print("wrote", out / "visdrone_vid.yaml")


if __name__ == "__main__":
    main()
