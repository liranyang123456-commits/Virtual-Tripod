#!/usr/bin/env python3
"""E5: VisDrone-VID-val MOT — BoT-SORT x CMC arms.

Arms: off (no CMC) | gated (sof, boxmot default) | naive (sof with
generate_mask monkeypatched to accept all pixels = ungated baseline).
GT: VisDrone val annotation track ids (10 classes, single-class MOT eval).
Metric: motmetrics MOTA / IDF1 / MOTP per sequence and pooled.
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

VR = ("/data/datasets/visdrone-vid/VisDrone2019-VID-val/"
      "VisDrone2019-VID-val")


def load_gt(ann):
    """VisDrone vid ann -> {frame: (ids Nx1, boxes Nx4)} for classes 1-10."""
    gt = {}
    for ln in open(ann):
        f = ln.strip().split(",")
        if len(f) < 8:
            continue
        fid, tid = int(f[0]), int(f[1])
        x, y, w, h = map(float, f[2:6])
        cat, score = int(f[7]), float(f[6])
        if cat in (0, 11) or w <= 0 or h <= 0:
            continue
        gt.setdefault(fid, []).append((tid, x, y, x + w, y + h))
    return {k: (np.array([t[0] for t in v]),
                np.array([[t[1], t[2], t[3], t[4]] for t in v]))
            for k, v in gt.items()}


def make_tracker(cmc_method):
    import dataclasses
    from boxmot.trackers.ocsort.tracker import OcSort
    from boxmot.trackers.ocsort.config import OcSortConfig
    cfg0 = OcSortConfig()
    if cmc_method == "off":
        cfg = dataclasses.replace(cfg0, use_cmc=False)
    else:
        cfg = dataclasses.replace(cfg0, use_cmc=True, cmc_method=cmc_method)
    return OcSort(config=cfg)


def run_seq(seq, ann, model, arm, naive_patch):
    import cv2
    import boxmot.trackers.common.motion.cmc.base as cmc_base
    orig = cmc_base.BaseCMC.generate_mask
    if naive_patch:
        def allmask(self, img, dets=None):
            return np.full(img.shape[:2], 255, np.uint8)
        cmc_base.BaseCMC.generate_mask = allmask
    try:
        tracker = make_tracker("sof")
        out = {}
        frames = sorted(glob.glob(f"{seq}/*.jpg"))
        for i, fp in enumerate(frames):
            im = cv2.imread(fp)
            det = model.predict(im, verbose=False, conf=0.25, imgsz=1024)[0]
            boxes = det.boxes.xyxy.cpu().numpy()
            confs = det.boxes.conf.cpu().numpy().reshape(-1, 1)
            clss = det.boxes.cls.cpu().numpy().reshape(-1, 1)
            d = np.concatenate([boxes, confs, clss], axis=1) \
                if len(boxes) else np.zeros((0, 6))
            r = tracker.update(d, im)
            if isinstance(r, tuple):
                r = r[0]
            r = np.asarray(r)
            out[i + 1] = r
    finally:
        cmc_base.BaseCMC.generate_mask = orig
    return out, load_gt(ann)


def eval_seq(pred, gt):
    import motmetrics as mm
    acc = mm.MOTAccumulator()
    fid_max = max(max(gt), max(pred)) if pred else max(gt)
    for fid in range(1, fid_max + 1):
        p = pred.get(fid, np.zeros((0,)))
        if len(p):
            pids = p[:, 4].astype(int)
            pbox = p[:, :4]
        else:
            pids, pbox = [], np.zeros((0, 4))
        if fid in gt:
            gids, gbox = gt[fid]
        else:
            gids, gbox = [], np.zeros((0, 4))
        acc.update(gids, list(pids),
                   mm.distances.iou_matrix(gbox, pbox, max_iou=0.45)
                   if len(pbox) and len(gbox) else None)
    mh = mm.metrics.create()
    s = mh.compute(acc, metrics=["mota", "idf1", "motp", "num_switches"],
                   name="x")
    return {k: float(v) for k, v in s.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/data/work/expE5_results.json")
    ap.add_argument("--probe", action="store_true")
    args = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO("/data/work/runs/baseline/weights/best.pt")
    seqs = sorted(glob.glob(f"{VR}/sequences/*"))[:5]

    if args.probe:
        seq = seqs[0]
        frames = sorted(glob.glob(f"{seq}/*.jpg"))[:3]
        tr = make_tracker("sof")
        import cv2
        for fp in frames:
            im = cv2.imread(fp)
            det = model.predict(im, verbose=False, conf=0.25,
                                imgsz=1024)[0]
            d = np.concatenate([det.boxes.xyxy.cpu().numpy(),
                                det.boxes.conf.cpu().numpy().reshape(-1, 1),
                                det.boxes.cls.cpu().numpy().reshape(-1, 1)],
                               axis=1) if len(det.boxes) else np.zeros((0, 6))
            r = tr.update(d, im)
            print(type(r), getattr(r, "shape", None),
                  [a for a in dir(r) if not a.startswith("_")][:12])
        return

    res = {arm: [] for arm in ("off", "gated", "naive")}
    for seq in seqs:
        name = os.path.basename(seq)
        ann = f"{VR}/annotations/{name}.txt"
        if not os.path.exists(ann):
            continue
        for arm in ("off", "gated", "naive"):
            pred, gt = run_seq(seq, ann, model, arm,
                               naive_patch=(arm == "naive"))
            m = eval_seq(pred, gt)
            res[arm].append({"seq": name, **m})
            print(f"{name} [{arm}]: MOTA {m['mota']:.3f}  IDF1 "
                  f"{m['idf1']:.3f}  SW {m['num_switches']}", flush=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    for arm in res:
        ms = [r for r in res[arm]]
        if ms:
            print(f"MEAN {arm}: MOTA {np.mean([m['mota'] for m in ms]):.3f} "
                  f"IDF1 {np.mean([m['idf1'] for m in ms]):.3f}")
    print("saved", args.out)


if __name__ == "__main__":
    main()