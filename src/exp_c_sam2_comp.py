#!/usr/bin/env python3
"""Experiment C: GT-pose compensation closed loop for SAM2.

Arm raw : Experiment A results (propagation on original frames).
Arm comp: stabilize every frame to the anchor view via GT pose + depth
          (multi-frame DIBR, calibrated Mid-Air conventions), re-run SAM2,
          measure IoU vs stabilized GT masks. Recovery = comp - raw.
"""
import glob
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
import h5py
import sys

sys.path.insert(0, "/data/work")
from midair_inject import quat_to_R, rotvec  # noqa: E402


def warp_mask_multi(masks, deps, K, Rs, ts, Ra, ta, H, W, f, dsc, dilate=True):
    """Binary warp of GT masks to anchor view (nearest-wins z-buffer).
    dilate=False for recursive/frame-to-frame transport (no per-step growth)."""
    Kd = torch.from_numpy(K.astype(np.float32)).cuda()
    zwin = torch.full((H * W,), float("inf"), device="cuda")
    out = torch.zeros(H * W, dtype=torch.uint8, device="cuda")
    for m, d, R, t in zip(masks, deps, Rs, ts):
        Rrel = Ra @ np.linalg.inv(R)
        trel = ta - Rrel @ t
        ys, xs = torch.meshgrid(torch.arange(H, dtype=torch.float32),
                                torch.arange(W, dtype=torch.float32),
                                indexing="ij")
        u = torch.stack([xs + .5, ys + .5], -1).reshape(-1, 2).cuda()
        dd = torch.from_numpy((d * dsc).astype(np.float32)).reshape(-1, 1).cuda()
        mk = torch.from_numpy(m.astype(np.float32)).reshape(-1, 1).cuda()
        X = torch.cat([(u - Kd[:2, 2]) / f * dd, dd], -1)
        Rt = torch.from_numpy(Rrel.astype(np.float32)).cuda()
        tt = torch.from_numpy(trel.astype(np.float32)).cuda()
        Xc = X @ Rt.T + tt
        z = Xc[:, 2]
        good = (z > 1e-3) & (mk[:, 0] > 0)
        up = Xc[:, :2] / z.clamp_min(1e-6).unsqueeze(1) * f + Kd[:2, 2]
        px = torch.floor(up[:, 0]).long()   # floor: identity maps 1:1
        py = torch.floor(up[:, 1]).long()
        inb = good & (px >= 0) & (px < W) & (py >= 0) & (py < H)
        flat = (py * W + px)[inb]
        zz = z[inb]
        upd = zz < zwin[flat]
        sel = flat[upd]
        out[sel] = 1
        zwin[flat] = torch.minimum(zwin[flat], zz)
    m = out.view(H, W).cpu().numpy().astype(np.uint8)
    if dilate:
        m = cv2.dilate(m, np.ones((3, 3), np.uint8))  # compensate sparsity
    return m


def main():
    from sam2.build_sam import build_sam2_video_predictor
    predictor = build_sam2_video_predictor(
        "configs/sam2.1/sam2.1_hiera_b+.yaml",
        "/data/models/sam2.1_hiera_base_plus.pt", device="cuda")

    expA = json.load(open("/data/work/expA_results.json"))
    # calibrated Mid-Air conventions (midair_inject grid search + visual QA)
    order, Rc, f, dsc = "xyzw", rotvec(0, math.pi / 2, 0), 576.0, 0.1

    tmp = Path("/data/work/expC_tmp"); tmp.mkdir(exist_ok=True)
    out = []
    for r in expA:
        scene, traj = r["scene"], r["traj"]
        if np.nanmedian(np.nan_to_num(r["ious"][-10:], nan=0)) < 0.05:
            continue  # skip GT-tracking failure family
        root = f"/data/datasets/midair/{'Kite' if scene in ('cloudy','sunny','foggy','sunset') else 'PLE'}_training/{scene}"
        colors = sorted(glob.glob(f"{root}/color_left/{traj}/*.JPEG"))
        depths = sorted(glob.glob(f"{root}/depth/{traj}/*.PNG"))
        segs = sorted(glob.glob(f"{root}/segmentation/{traj}/*.PNG"))
        h = h5py.File(f"{root}/sensor_records.hdf5", "r")
        att = np.array(h[traj]["groundtruth"]["attitude"])
        pos = np.array(h[traj]["groundtruth"]["position"])

        n = min(len(colors), len(segs))
        eff = min(120, n)
        s0 = (n - eff) // 2
        idxs = list(range(s0, s0 + eff, 2))
        H = W = 512
        K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])

        # recompute init class + GT masks (same recipe as expA v2)
        def largest(mask, min_area):
            nn, lab, stats, _ = cv2.connectedComponentsWithStats(
                mask.astype(np.uint8), 8)
            if nn <= 1:
                return None
            i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            return (lab == i).astype(np.uint8) if stats[i, 4] >= min_area else None

        init_cls = r.get("init_class", 4)
        m0 = None
        for cls in (init_cls, 4, 5, 6, 8, 2, 3):
            m0 = largest(cv2.imread(segs[idxs[0]],
                        cv2.IMREAD_UNCHANGED) == cls, 2000)
            if m0 is not None:
                init_cls = cls
                break
        if m0 is None:
            continue
        prev = None
        gt = []
        for i in idxs:
            seg = cv2.imread(segs[i], cv2.IMREAD_UNCHANGED)
            m = (seg == init_cls).astype(np.uint8)
            nn, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
            best, bs = None, 0.0
            for k in range(1, nn):
                if stats[k, 4] < 300:
                    continue
                comp = (lab == k).astype(np.uint8)
                s = float((np.logical_and(comp, prev)).sum()) if prev is not None \
                    else float(stats[k, 4])
                if s > bs:
                    best, bs = comp, s
            gt.append(best)
            if best is not None:
                prev = best > 0
        if gt[0] is None:
            continue

        def pose(i):
            rec = min(4 * i, len(att) - 1)
            R = quat_to_R(att[rec], order) @ Rc.T
            t = pos[rec]
            R = R.T
            t = -R @ t
            return R, t

        anchor = pose(idxs[0])
        Rs = [pose(i) for i in idxs]
        # rolling-anchor stabilization: chunk of 10 frames, anchor = chunk
        # start pose -> per-chunk cumulative rotation stays small
        CHUNK = 10
        stage = tmp / f"{scene}_{traj}"
        if stage.exists():
            for x in stage.glob("*.jpg"):
                x.unlink()
        stage.mkdir(parents=True, exist_ok=True)
        gt_stab = []
        from midair_inject import warp_multi
        for j, i in enumerate(idxs):
            c0 = idxs[(j // CHUNK) * CHUNK]           # chunk anchor frame
            Ra, ta = pose(c0)
            nb = range(max(idxs[0], i - 4), min(idxs[-1], i + 4) + 1, 2)
            frames = [cv2.resize(cv2.imread(colors[k]), (512, 512))
                      for k in nb]
            deps = [cv2.resize(cv2.imread(depths[k], cv2.IMREAD_UNCHANGED)
                    .astype(np.float32), (512, 512),
                    interpolation=cv2.INTER_NEAREST) for k in nb]
            poses = [pose(k) for k in nb]
            im, cov = warp_multi(frames, deps, K,
                                 [p[0] for p in poses], [p[1] for p in poses],
                                 Ra, ta, (512, 512), f, dsc)
            cv2.imwrite(str(stage / f"{j*5:05d}.jpg"), im,
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            if gt[j] is not None:
                Rj, tj = pose(i)
                ms = [cv2.resize(gt[j], (512, 512),
                                 interpolation=cv2.INTER_NEAREST)]
                gm = warp_mask_multi(ms, [deps[[k for k in nb].index(i)]
                                          if i in nb else deps[0]],
                                     K, [Rj], [tj], Ra, ta, 512, 512, f, dsc)
                gt_stab.append(gm)
            else:
                gt_stab.append(None)
        m0s = gt_stab[0] if gt_stab[0] is not None else \
            cv2.resize(gt[0], (512, 512), interpolation=cv2.INTER_NEAREST)
        state = predictor.init_state(video_path=str(stage))
        predictor.reset_state(state)
        predictor.add_new_mask(state, 0, 1,
                               torch.from_numpy(m0s > 0).cuda())
        ious_c = [1.0] * len(idxs)
        for fi, oids, logits in predictor.propagate_in_video(state):
            m = (logits[0, 0] > 0).cpu().numpy()
            g = gt_stab[fi]
            if g is not None:
                inter = np.logical_and(m, g).sum()
                union = np.logical_or(m, g).sum()
                ious_c[fi] = float(inter / union) if union else float("nan")
        raw = r["ious"][:len(ious_c)]
        out.append({"scene": scene, "traj": traj,
                    "dose": r["dose_median"],
                    "iou_raw": raw, "iou_comp": ious_c})
        print(f"{scene}/{traj}: dose {r['dose_median']:.3f}  raw "
              f"{np.nanmedian(raw[-10:]):.3f} -> comp "
              f"{np.nanmedian(ious_c[-10:]):.3f}", flush=True)
        del state
        torch.cuda.empty_cache()
    Path("/data/work/expC_results.json").write_text(json.dumps(out, indent=1))
    print("saved /data/work/expC_results.json")


if __name__ == "__main__":
    main()
