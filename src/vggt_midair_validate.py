#!/usr/bin/env python3
"""Validate the VGGT pseudo-GT pipeline on Mid-Air native GT.

Run VGGT on 3 Mid-Air sequences (varied dose), compare its relative
rotations against the sensor-record GT with the same conventions used
for the VisDrone pseudo-GT, and report median rotation error.  This
anchors the pseudo-GT accuracy claim on a domain-matched GT instead of
the EuRoC indoor benchmark.
"""
import glob
import json
import math
import sys
from pathlib import Path

import cv2
# import h5py  # not needed on the validation layout
import numpy as np

sys.path.insert(0, "/data/egomatch_work/repos/vggt")


def quat_to_R(q, order="xyzw"):
    """Quaternion to rotation matrix (Mid-Air convention: xyzw)."""
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rotvec(rx, ry, rz):
    import math as _m
    cx, sx = _m.cos(rx), _m.sin(rx)
    cy, sy = _m.cos(ry), _m.sin(ry)
    cz, sz = _m.cos(rz), _m.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx

REPO = "/data/egomatch_work/repos/vggt"
W = "/data/ego_uav/VGGT-1B"
PY = "/data/egomatch_work/venvs/vggt/bin/python"  # informational only


def rot_angle(R):
    return math.degrees(math.acos(max(-1, min(1, (np.trace(R) - 1) / 2))))


def main():
    import torch
    from vggt.models.vggt import VGGT
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    model = VGGT()
    ckpt = torch.load(str(Path(W) / "model.pt"), map_location="cpu",
                      weights_only=False)
    if isinstance(ckpt, dict) and "model" in ckpt:
        ckpt = ckpt["model"]
    if any(k.startswith("model.") for k in ckpt):
        ckpt = {k[len("model."):]: v for k, v in ckpt.items()}
    missing, unexpected = model.load_state_dict(ckpt, strict=False)
    print(f"ckpt loaded: missing={len(missing)} "
          f"unexpected={len(unexpected)}")
    model.eval()

    order, Rc = "xyzw", rotvec(0, math.pi / 2, 0)
    out = []
    for root, traj, n_views, stride in (
            ("/data/datasets/midair/Kite_training/sunny",
             "trajectory_0000", 16, 60),
            ("/data/datasets/midair/Kite_training/sunny",
             "trajectory_0020", 16, 20),
            ("/data/datasets/midair/PLE_training/fall",
             "trajectory_4023", 16, 40)):
        colors = sorted(glob.glob(f"{root}/color_left/{traj}/*.JPEG"))
        frame_ids = [int(Path(c).stem) for c in colors]
        idxs = list(range(len(colors)))[:16]
        att = np.load(Path(root) /
                      f"att_{traj.split('_')[1]}.npy")
        imgs = []
        for i in idxs:
            im = cv2.imread(colors[i])
            im = cv2.resize(im, (518, 280))
            imgs.append(torch.from_numpy(
                cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32)
                / 255.).permute(2, 0, 1))
        x = torch.stack(imgs)[None]
        with torch.no_grad():
            pred = model(x)
        extri, _ = pose_encoding_to_extri_intri(
            pred["pose_enc"], image_size_hw=(280, 518))
        E = extri[0].cpu().numpy()          # (S,3,4) w2c (per conv tests)

        def pose_w2c(slot):
            rec = min(4 * frame_ids[slot], len(att) - 1)
            return (quat_to_R(att[rec], order) @ Rc.T).T

        errs = []
        for a in range(len(idxs)):
            for b in range(a + 1, len(idxs)):
                Rv = E[b, :, :3] @ E[a, :, :3].T
                Rg = pose_w2c(b) @ pose_w2c(a).T
                errs.append(rot_angle(Rv @ Rg.T))
        out.append({"root": root.split("/")[-2], "traj": traj,
                    "n_pairs": len(errs),
                    "median_deg": float(np.median(errs)),
                    "p90_deg": float(np.percentile(errs, 90))})
        print(f"{root.split('/')[-2]}/{traj}: pairs={len(errs)} "
              f"median={np.median(errs):.3f} deg "
              f"p90={np.percentile(errs, 90):.3f} deg", flush=True)
    all_err = [e for r in out for e in []]  # per-pair not stored; report per-traj
    json.dump(out, open("/data/ego_uav/vggt_midair_val.json", "w"), indent=1)
    print("saved /data/ego_uav/vggt_midair_val.json")


if __name__ == "__main__":
    main()
