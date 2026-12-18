#!/usr/bin/env python3
"""Validate VGGT camera rotations against Mid-Air ground truth (v2).

Part A (`infer`, VGGT environment): for each trajectory, VGGT on the same
view selection as the VisDrone release (stride 2 frames, up to 64 views,
long side 518 px, fp32) with two input preprocessings:
  release : ImageNet mean/std applied before the model (what vggt_dump.py
            did; VGGT's aggregator normalises again internally)
  official: pixels in [0, 1] (VGGT's own load_and_preprocess_images)
and save the world-to-camera rotations.

Part B (`eval`, any machine with h5py): read the ground-truth attitude,
and for both quaternion orders and both direction conventions compare all
view pairs. The camera-to-body rotation C is unknown but constant, so it
is estimated by aligning rotation axes (hand-eye, Kabsch) on half of the
pairs and the error is reported on the other half; the angle of a relative
rotation does not depend on C at all, which is reported separately.
"""
import argparse
import glob
import json
import math
import os
import sys

import numpy as np


# ------------------------------------------------------------------ infer
def infer(a):
    import cv2
    import torch
    sys.path.insert(0, a.repo)
    from vggt.models.vggt import VGGT
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    model = VGGT()
    ck = torch.load(f"{a.weights}/model.pt", map_location="cpu",
                    weights_only=False)
    if isinstance(ck, dict) and "model" in ck:
        ck = ck["model"]
    if any(k.startswith("model.") for k in ck):
        ck = {k[6:]: v for k, v in ck.items()}
    miss, unexp = model.load_state_dict(ck, strict=False)
    print("ckpt missing", len(miss), "unexpected", len(unexp), flush=True)
    model = model.eval().cuda()
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    out = {}
    for traj in a.trajs.split(","):
        # frame number from the file name (000123.JPEG), so a partial copy
        # of a trajectory keeps its indices
        files = {int(os.path.basename(p).split(".")[0]): p for p in
                 glob.glob(f"{a.root}/color_left/{traj}/*.JPEG")}
        idx = [a.start + a.stride * k for k in range(a.views)
               if a.start + a.stride * k in files]
        if len(idx) < 8:
            print(traj, "too few frames", len(idx))
            continue
        imgs = []
        for i in idx:
            im = cv2.imread(files[i])
            h, w = im.shape[:2]
            s = 518 / max(h, w)
            im = cv2.resize(im, (int(w * s) // 14 * 14, int(h * s) // 14 * 14))
            imgs.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        raw = np.stack(imgs).astype(np.float32) / 255.0
        hw = imgs[0].shape[:2]
        for var, arr in (("release", (raw - mean) / std), ("official", raw)):
            x = torch.from_numpy(arr).permute(0, 3, 1, 2).cuda()
            with torch.no_grad():
                pred = model(x)
            E, _ = pose_encoding_to_extri_intri(pred["pose_enc"].float(),
                                                image_size_hw=hw)
            out[f"{traj}/{var}"] = E[0].cpu().numpy()
            del pred, x
            torch.cuda.empty_cache()
        out[f"{traj}/frames"] = np.array(idx)
        print(traj, len(idx), "views", flush=True)
    np.savez(a.out, **out)
    print("saved", a.out)


# ------------------------------------------------------------------ eval
def quat_R(q, order):
    if order == "xyzw":
        x, y, z, w = q
    else:
        w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def ang(R):
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))


def axis(R):
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def kabsch(P, Q, w):
    """Rotation M minimising sum w |M p - q|^2."""
    H = (P * w[:, None]).T @ Q
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    return Vt.T @ D @ U.T


def pair_rots(Rv, B, pairs):
    X = [Rv[i] @ Rv[j].T for i, j in pairs]          # VGGT camera relative
    Y = [B[i].T @ B[j] for i, j in pairs]            # GT body relative
    return X, Y


def calibrated(a):
    """Fixed convention + one extrinsic for all trajectories.

    Convention (quaternion order, direction) and the camera-to-body
    rotation are chosen on the calibration trajectory (--calib, official
    preprocessing, half of its pairs); every trajectory and preprocessing
    is then scored with that single convention and extrinsic. Permuting
    quaternion components leaves relative rotation ANGLES unchanged, so
    the convention can only be identified from full rotations."""
    import h5py
    dumps = [d.split("=") for d in a.dumps.split(",")]   # root=npz pairs
    data = []
    for root, npz in dumps:
        z = np.load(npz)
        h = h5py.File(f"{root}/sensor_records.hdf5", "r")
        for traj in sorted({k.split("/")[0] for k in z.files}):
            fr = z[f"{traj}/frames"]
            att = np.array(h[traj]["groundtruth"]["attitude"])
            rec = np.minimum(4 * fr, len(att) - 1)
            data.append((f"{os.path.basename(os.path.dirname(root))}/"
                         f"{os.path.basename(root)}/{traj}", z, traj,
                         att[rec]))
    cal = [d for d in data if d[0].endswith(a.calib)][0]
    n = len(cal[3])
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    fit = np.random.default_rng(0).random(len(pairs)) < 0.5
    best = None
    for order in ("wxyz", "xyzw"):
        for direc in ("body2world", "world2body"):
            B = [quat_R(q, order) for q in cal[3]]
            B = B if direc == "body2world" else [b.T for b in B]
            X, Y = pair_rots(cal[1][f"{cal[2]}/official"][:, :, :3], B, pairs)
            ag = np.array([ang(y) for y in Y])
            w = np.where(fit & (ag > 0.5), ag, 0.0)
            Ct = kabsch(np.array([axis(y) for y in Y]),
                        np.array([axis(x) for x in X]), w)
            e = np.median([ang(X[k].T @ Ct @ Y[k] @ Ct.T)
                           for k in np.flatnonzero(~fit)])
            print(f"calibration {cal[0]}: {order} {direc:10s} held-out "
                  f"median {e:.3f} deg, C angle {ang(Ct):.1f} deg")
            if best is None or e < best[0]:
                best = (e, order, direc, Ct)
    _, order, direc, Ct = best
    print(f"chosen: {order} {direc}, C angle {ang(Ct):.1f} deg "
          f"(OpenCV camera -> forward-right-down body is 120.0 deg)")
    report = {"convention": [order, direc], "C": Ct.tolist(), "rows": []}
    for name, z, traj, q in data:
        n = len(q)
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        B = [quat_R(x, order) for x in q]
        B = B if direc == "body2world" else [b.T for b in B]
        cons = np.array([j - i == 1 for i, j in pairs])
        for var in ("release", "official"):
            X, Y = pair_rots(z[f"{traj}/{var}"][:, :, :3], B, pairs)
            err = np.array([ang(X[k].T @ Ct @ Y[k] @ Ct.T)
                            for k in range(len(pairs))])
            ag = np.array([ang(y) for y in Y])
            row = {"traj": name, "prep": var, "n_views": n,
                   "err_median": float(np.median(err)),
                   "err_p90": float(np.percentile(err, 90)),
                   "err_consec_median": float(np.median(err[cons])),
                   "gt_median": float(np.median(ag)),
                   "gt_consec_median": float(np.median(ag[cons]))}
            report["rows"].append(row)
            print(f"{name:40s} {var:8s} err median {row['err_median']:.3f} "
                  f"p90 {row['err_p90']:.3f} | consecutive "
                  f"{row['err_consec_median']:.3f} | GT median "
                  f"{row['gt_median']:.2f}, consecutive "
                  f"{row['gt_consec_median']:.3f}", flush=True)
    json.dump(report, open(a.out, "w"), indent=1)


def evaluate(a):
    import h5py
    z = np.load(a.dump)
    trajs = sorted({k.split("/")[0] for k in z.files})
    h = h5py.File(f"{a.root}/sensor_records.hdf5", "r")
    report = {}
    for traj in trajs:
        fr = z[f"{traj}/frames"]
        att = np.array(h[traj]["groundtruth"]["attitude"])
        rec = np.minimum(4 * fr, len(att) - 1)     # 100 Hz records, 25 fps
        n = len(fr)
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        rng = np.random.default_rng(0)
        fit = rng.random(len(pairs)) < 0.5
        res = {}
        for var in ("release", "official"):
            E = z[f"{traj}/{var}"]                   # (n,3,4) w2c
            Rv = E[:, :, :3]
            best = None
            for order in ("wxyz", "xyzw"):
                B = [quat_R(att[r], order) for r in rec]
                for direc in ("body2world", "world2body"):
                    Bc = B if direc == "body2world" else [b.T for b in B]
                    X = [Rv[i] @ Rv[j].T for i, j in pairs]          # vggt
                    Y = [Bc[i].T @ Bc[j] for i, j in pairs]          # gt
                    av = np.array([ang(x) for x in X])
                    ag = np.array([ang(y) for y in Y])
                    w = np.where(fit & (ag > 0.5), ag, 0.0)
                    Ct = kabsch(np.array([axis(y) for y in Y]),
                                np.array([axis(x) for x in X]), w)
                    err = np.array([ang(X[k].T @ Ct @ Y[k] @ Ct.T)
                                    for k in range(len(pairs))])
                    cons = np.array([j - i == 1 for i, j in pairs])
                    r = {"order": order, "dir": direc,
                         "angle_absdiff_median": float(np.median(
                             np.abs(av - ag))),
                         "err_median_test": float(np.median(err[~fit])),
                         "err_p90_test": float(np.percentile(err[~fit], 90)),
                         "err_median_consecutive": float(np.median(
                             err[cons & ~fit])) if (cons & ~fit).any()
                         else float("nan"),
                         "gt_angle_median": float(np.median(ag)),
                         "gt_angle_consecutive_median": float(np.median(
                             ag[cons])),
                         "C_angle_deg": ang(Ct)}
                    if best is None or r["err_median_test"] < best[
                            "err_median_test"]:
                        best = r
            res[var] = best
        report[traj] = res
        for var in ("release", "official"):
            b = res[var]
            print(f"{traj} {var:8s} order={b['order']} {b['dir']:10s} "
                  f"|angle diff| med {b['angle_absdiff_median']:.3f} deg | "
                  f"rel-rot err med {b['err_median_test']:.3f} p90 "
                  f"{b['err_p90_test']:.3f} consecutive "
                  f"{b['err_median_consecutive']:.3f} | GT rot med "
                  f"{b['gt_angle_median']:.2f} (consec "
                  f"{b['gt_angle_consecutive_median']:.3f}) | C "
                  f"{b['C_angle_deg']:.1f} deg", flush=True)
    json.dump(report, open(a.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("infer", "eval", "calibrated"))
    ap.add_argument("--dumps", default="",
                    help="comma list of <midair root>=<npz> for calibrated")
    ap.add_argument("--calib", default="sunny/trajectory_0000")
    ap.add_argument("--root", default="/data/datasets/midair/Kite_training/sunny")
    ap.add_argument("--trajs", default="trajectory_0000,trajectory_0010,"
                    "trajectory_0020,trajectory_0005,trajectory_0015")
    ap.add_argument("--start", type=int, default=100)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--views", type=int, default=64)
    ap.add_argument("--repo", default="/data/egomatch_work/repos/vggt")
    ap.add_argument("--weights", default="/data/ego_uav/VGGT-1B")
    ap.add_argument("--dump", default="/data/ego_uav/vggt_midair_val2.npz")
    ap.add_argument("--out", default="/data/ego_uav/vggt_midair_val2.npz")
    a = ap.parse_args()
    {"infer": infer, "eval": evaluate, "calibrated": calibrated}[a.mode](a)


if __name__ == "__main__":
    main()
