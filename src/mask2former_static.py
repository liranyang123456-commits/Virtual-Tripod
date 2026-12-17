#!/usr/bin/env python3
"""Mask2Former panoptic segmentation -> static/dynamic mask per frame.

Static classes (urban, COCO-panoptic mapping): road, sidewalk, building,
wall, fence, pole, traffic light, traffic sign, vegetation, terrain, sky.
Dynamic-capable: person, bicycle, car, motorcycle, bus, truck, train.
Output: <out>/<frame>.png with 255=static, 128=dynamic-capable, 0=other.
"""
import argparse
import glob
import os

import cv2
import numpy as np
import torch

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

STATIC = {"road", "sidewalk", "building", "wall", "fence", "pole",
          "traffic light", "traffic sign", "vegetation", "terrain",
          "sky", "mountain", "sand", "bridge", "roof"}
DYNAMIC = {"person", "bicycle", "car", "motorcycle", "bus", "truck",
           "train", "boat"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--size", type=int, default=640)
    args = ap.parse_args()
    from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
    proc = AutoImageProcessor.from_pretrained(
        "facebook/mask2former-swin-tiny-coco-panoptic")
    model = Mask2FormerForUniversalSegmentation.from_pretrained(
        "facebook/mask2former-swin-tiny-coco-panoptic").cuda().eval()
    files = sorted(glob.glob(f"{args.seq_root}/*.jpg".replace("//", "/"))
                   or glob.glob(f"{args.seq_root}/*.JPEG"))
    os.makedirs(args.out, exist_ok=True)
    for k, f in enumerate(files[::args.stride]):
        im = cv2.imread(f)
        im = cv2.resize(im, (args.size, args.size))
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        from PIL import Image
        inp = proc(images=rgb, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model(**inp)
        pan = proc.post_process_panoptic_segmentation(
            out, target_sizes=[(args.size, args.size)])[0]
        seg = pan["segmentation"].cpu().numpy()
        lut = np.zeros(int(seg.max()) + 1, np.uint8)
        for s in pan["segments_info"]:
            name = model.config.id2label.get(s["label_id"], "")
            lut[s["id"]] = 255 if name in STATIC else (
                128 if name in DYNAMIC else 0)
        m = lut[seg]
        cv2.imwrite(f"{args.out}/{os.path.basename(f)}.png", m)
        if k % 20 == 0:
            sv = {v: int((m == v).sum()) for v in (255, 128, 0)}
            print(f"[{k}] {os.path.basename(f)} static "
                  f"{sv[255]/m.size:.2f} dyn {sv[128]/m.size:.2f}",
                  flush=True)
    print("done ->", args.out)


if __name__ == "__main__":
    main()
