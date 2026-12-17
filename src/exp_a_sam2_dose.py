#!/usr/bin/env python3
"""Experiment A: SAM2 video segmentation degradation vs GT ego-motion dose.

Native Mid-Air trajectories (zero simulation). Dose axis = GT |angular velocity|
from sensor_records.hdf5 (100Hz, frame i -> record 4i). Init mask from
segmentation GT (largest stable component), propagate with SAM2, measure IoU
decay. Output: expA_results.json (per-trajectory, per-frame IoU + dose).
"""
import argparse
import glob
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import h5py


def pick_trajectories(root, want=8, min_frames=200):
    h = h5py.File(f"{root}/sensor_records.hdf5", "r")
    stats = []
    for t in h.keys():
        n = len(glob.glob(f"{root}/color_left/{t}/*.JPEG"))
        if n < min_frames:
            continue
        av = np.array(h[t]["groundtruth"]["angular_velocity"])
        w = np.linalg.norm(av, axis=1)
        stats.append((float(np.median(w)), t))
    stats.sort()
    idx = np.linspace(0, len(stats) - 1, min(want, len(stats))).round().astype(int)
    return [stats[i] for i in idx]


def largest_component(mask, min_area=500):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[i, cv2.CC_STAT_AREA] < min_area:
        return None
    return (lab == i).astype(np.uint8)


def iou(a, b):
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union > 0 else float("nan")


def track_gt_masks(segs, idxs, cls, min_area=300):
    """Track one component of class cls across frames by max-IoU matching."""
    prev = None
    out = []
    for i in idxs:
        seg = cv2.imread(segs[i], cv2.IMREAD_UNCHANGED)
        if seg is None:
            out.append(None); continue
        m = (seg == cls).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
        best, best_score = None, 0.0
        for k in range(1, n):
            if stats[k, cv2.CC_STAT_AREA] < min_area:
                continue
            comp = (lab == k).astype(np.uint8)
            s = iou(comp > 0, prev) if prev is not None else \
                float(stats[k, cv2.CC_STAT_AREA])
            if s > best_score:
                best, best_score = comp, s
        out.append(best)
        if best is not None:
            prev = best > 0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", default=(
        "/data/datasets/midair/Kite_training/cloudy,"
        "/data/datasets/midair/Kite_training/sunny,"
        "/data/datasets/midair/Kite_training/foggy,"
        "/data/datasets/midair/Kite_training/sunset,"
        "/data/datasets/midair/PLE_training/spring,"
        "/data/datasets/midair/PLE_training/fall,"
        "/data/datasets/midair/PLE_training/winter,"
        "/data/datasets/midair/Kite_test/cloudy,"
        "/data/datasets/midair/Kite_test/sunny,"
        "/data/datasets/midair/Kite_test/foggy,"
        "/data/datasets/midair/Kite_test/sunset,"
        "/data/datasets/midair/PLE_test/spring,"
        "/data/datasets/midair/PLE_test/fall,"
        "/data/datasets/midair/PLE_test/winter"))
    ap.add_argument("--out", default="/data/work/expA_results_v3.json")
    ap.add_argument("--clip-frames", type=int, default=60, help="frames per clip")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--n-traj", type=int, default=16)
    args = ap.parse_args()

    from sam2.build_sam import build_sam2_video_predictor
    device = "cuda"
    predictor = build_sam2_video_predictor(
        "configs/sam2.1/sam2.1_hiera_b+.yaml",
        "/data/models/sam2.1_hiera_base_plus.pt", device=device)

    results = []
    tmp = Path("/data/work/expA_tmp"); tmp.mkdir(exist_ok=True)
    for root in [r for r in args.roots.split(",") if Path(r).exists()]:
      trajs = pick_trajectories(root, args.n_traj)
      h = h5py.File(f"{root}/sensor_records.hdf5", "r")
      for w_med, traj in trajs:
        colors = sorted(glob.glob(f"{root}/color_left/{traj}/*.JPEG"))
        segs = sorted(glob.glob(f"{root}/segmentation/{traj}/*.PNG"))
        if not segs:
            continue
        av = np.array(h[traj]["groundtruth"]["angular_velocity"])
        n = min(len(colors), len(segs))
        eff = min(args.clip_frames * args.stride, n)
        s0 = (n - eff) // 2
        idxs = list(range(s0, s0 + eff, args.stride))
        recs = [min(4 * i, len(av) - 1) for i in idxs]
        dose = [float(np.linalg.norm(av[r])) for r in recs]
        stage = tmp / f"{Path(root).name}_{traj}"
        if stage.exists():
            for f in stage.glob("*.jpg"):
                f.unlink()
        stage.mkdir(parents=True, exist_ok=True)
        for j, i in enumerate(idxs):
            im = cv2.imread(colors[i])
            im = cv2.resize(im, (512, 512))
            cv2.imwrite(str(stage / f"{j*5:05d}.jpg"), im,
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
        # choose class + init mask, then GT-track across frames
        m0 = None
        for cls in (4, 5, 6, 8, 2, 3):
            seg0 = cv2.imread(segs[idxs[0]], cv2.IMREAD_UNCHANGED)
            if seg0 is None:
                continue
            m0 = largest_component(seg0 == cls, min_area=2000)
            if m0 is not None:
                init_cls = cls
                break
        if m0 is None:
            print(f"{traj}: no init component, skip"); continue
        gt_masks = track_gt_masks(segs, idxs, init_cls)
        if gt_masks[0] is None:
            continue
        m0 = cv2.resize(gt_masks[0], (512, 512),
                        interpolation=cv2.INTER_NEAREST)
        gt_masks = [None if g is None else cv2.resize(
            g, (512, 512), interpolation=cv2.INTER_NEAREST) for g in gt_masks]
        state = predictor.init_state(video_path=str(stage))
        predictor.reset_state(state)
        _, _, _ = predictor.add_new_mask(state, 0, 1,
                                         torch.from_numpy(m0 > 0).to(device))
        ious = [1.0] * len(idxs)
        for fi, oids, logits in predictor.propagate_in_video(state):
            m = (logits[0, 0] > 0).cpu().numpy()
            g = gt_masks[fi]
            ious[fi] = iou(m, g > 0) if g is not None else float("nan")
        results.append({"scene": Path(root).name, "traj": traj,
                        "init_class": int(init_cls),
                        "dose_median": float(np.median(dose)),
                        "dose_per_frame": dose, "ious": ious})
        print(f"{Path(root).name}/{traj}: dose {np.median(dose):.3f}  "
              f"IoU last10 median {np.nanmedian(ious[-10:]):.3f}  "
              f"min {np.nanmin(ious):.3f}", flush=True)
        del state
        torch.cuda.empty_cache()
    Path(args.out).write_text(json.dumps(results, indent=1))
    print("saved", args.out)


if __name__ == "__main__":
    main()
