#!/usr/bin/env python3
"""Mid-Air ego-motion injection via multi-frame DIBR (perfect GT depth+pose).

Stage 1 -- self-calibration: warp frame0 -> frame_n with GT relative pose,
compare with real frame_n; grid-search focal & depth scale; report PSNR.
Stage 2 -- dose injection: designed virtual trajectories (sweep+yaw+gust),
rendered by z-buffer compositing of multiple source frames (holes ~0).
"""
import argparse
import glob
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
import h5py


def quat_to_R(q, order="wxyz"):
    if order == "xyzw":
        x, y, z, w = q
    else:
        w, x, y, z = q
    n = math.sqrt(w*w + x*x + y*y + z*z)
    w, x, y, z = w/n, x/n, y/n, z/n
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
        [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
        [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])


def load_traj(root, traj, cam="color_left", stride=5, max_frames=40):
    colors = sorted(glob.glob(f"{root}/{cam}/{traj}/*.JPEG"))[::stride][:max_frames]
    depths = sorted(glob.glob(f"{root}/depth/{traj}/*.PNG"))[::stride][:max_frames]
    h = h5py.File(f"{root}/sensor_records.hdf5", "r")
    g = h[traj]
    att = np.array(g["groundtruth"]["attitude"])
    pos = np.array(g["groundtruth"]["position"])
    av = np.array(g["groundtruth"]["angular_velocity"])
    n = len(colors)
    # groundtruth @ 100 Hz, frames @ 25 fps -> record = frame_idx * 4
    total_frames = att.shape[0] // 4
    rec = (np.arange(n) * stride * 4).clip(0, len(att) - 1).astype(int)
    frames = [cv2.imread(p) for p in colors]
    deps = [cv2.imread(p, cv2.IMREAD_UNCHANGED).astype(np.float32) for p in depths]
    return frames, deps, att[rec], pos[rec], av[rec]


def warp_multi(srcs, deps, K, Rs, ts, Rv, tv, out_hw, f_scale, d_scale):
    """Composite-warp multiple source frames (pose Rs,ts) into virtual (Rv,tv).
    Rs/ts: world->cam. Returns image, coverage."""
    H, W = out_hw
    f = K[0, 0]
    Kd = torch.from_numpy(K.astype(np.float32)).cuda()
    zwin = torch.full((H * W,), float("inf"), device="cuda")
    img_acc = torch.zeros(H * W, 3, device="cuda")
    cnt = torch.zeros(H * W, device="cuda")
    for im, d, R, t in zip(srcs, deps, Rs, ts):
        Rrel = Rv @ np.linalg.inv(R)          # src cam -> virtual cam
        trel = tv - Rrel @ t
        ys, xs = torch.meshgrid(torch.arange(H, dtype=torch.float32),
                                torch.arange(W, dtype=torch.float32),
                                indexing="ij")
        u = torch.stack([xs + 0.5, ys + 0.5], -1).reshape(-1, 2).cuda()
        dd = torch.from_numpy((d * d_scale).astype(np.float32)).reshape(-1, 1).cuda()
        rgb = torch.from_numpy(im.astype(np.float32)).reshape(-1, 3).cuda()
        X = torch.cat([(u - Kd[:2, 2]) / f * dd, dd], -1)
        Rt = torch.from_numpy(Rrel.astype(np.float32)).cuda()
        tt = torch.from_numpy(trel.astype(np.float32)).cuda()
        Xc = X @ Rt.T + tt
        z = Xc[:, 2]
        good = z > 1e-3
        up = Xc[:, :2] / z.clamp_min(1e-6).unsqueeze(1) * f + Kd[:2, 2]
        px = up[:, 0].round().long()
        py = up[:, 1].round().long()
        inb = good & (px >= 0) & (px < W) & (py >= 0) & (py < H)
        px, py, z, rgb = px[inb], py[inb], z[inb], rgb[inb]
        flat = py * W + px
        # z-buffer composite: only sources nearer than current winner contribute
        znow = zwin[flat]
        m = z < znow * 0.999
        if m.any():
            sel = flat[m]
            # average colors among the new winners
            ca = torch.zeros(H * W, 3, device="cuda")
            cn = torch.zeros(H * W, device="cuda")
            ca.index_add_(0, sel, rgb[m])
            cn.index_add_(0, sel, torch.ones(len(sel), device="cuda"))
            newm = cn > 0
            img_acc[newm] = ca[newm] / cn[newm, None]
            zwin[flat] = torch.minimum(znow, z)
            cnt[flat] = 1
    img = img_acc.view(H, W, 3).clamp(0, 255).cpu().numpy().astype(np.uint8)
    cov = (cnt.view(H, W) > 0).float().mean().item()
    return img, cov


LEVELS = {
    "L0_hover": dict(rates=dict(), gust=dict(), hz=dict(),
                     amp_px=(0, 0), period=6.0),
    "L1_sweep_mild": dict(rates={"yaw": 5}, gust={"yaw": 1.0},
                          hz={"yaw": 1.0}, amp_px=(70, 25), period=6.0),
    "L2_sweep_mod": dict(rates={"yaw": 10}, gust={"yaw": 2.0},
                         hz={"yaw": 1.5}, amp_px=(120, 35), period=4.0),
    "L3_sweep_strong": dict(rates={"yaw": 18}, gust={"yaw": 3.5},
                            hz={"yaw": 2.5}, amp_px=(160, 50), period=3.0),
}


def rotvec(wx, wy, wz):
    v = np.array([wx, wy, wz], np.float64)
    th = np.linalg.norm(v)
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * (Kx @ Kx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/data/datasets/midair/Kite_training/cloudy")
    ap.add_argument("--traj", default="trajectory_3000")
    ap.add_argument("--out", required=True)
    ap.add_argument("--clip-len", type=int, default=80)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    frames, deps, atts, poss, avs = load_traj(args.root, args.traj)
    n = len(frames)
    H, W = frames[0].shape[:2]
    print(f"loaded {n} views {W}x{H}; natural |ang.vel| median "
          f"{np.median(np.linalg.norm(avs, axis=1)):.3f} rad/s")
    mid = n // 2

    # --- Stage 1: convention grid search on GT poses ---
    # unknowns: quat order, w2c/c2w, camera mounting rotation, focal, depth scale
    from itertools import product
    tgt = mid + 1
    ref = frames[tgt].astype(np.float32)
    cand_rot = {"I": (0, 0, 0), "Rz90": (0, 0, math.pi/2), "Rzm90": (0, 0, -math.pi/2),
                "Rx90": (math.pi/2, 0, 0), "Rxm90": (-math.pi/2, 0, 0),
                "Rx180": (math.pi, 0, 0), "Ry90": (0, math.pi/2, 0), "Rym90": (0, -math.pi/2, 0)}
    cams = {k: rotvec(*v) for k, v in cand_rot.items()}
    results = []
    for order, mode, cname, f, dsc in product(
            ("wxyz", "xyzw"), ("w2c", "c2w"), cams, (448.0, 512.0, 576.0),
            (0.001, 0.01, 0.1)):
        Rc = cams[cname]
        def pose(i):
            R = quat_to_R(atts[i], order) @ Rc.T
            t = poss[i]
            if mode == "c2w":
                R = R.T
                t = -R @ t
            return R, t
        R0, t0 = pose(mid)
        Rn, tn = pose(tgt)
        K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
        im, cov = warp_multi([frames[mid]], [deps[mid]], K, [R0], [t0],
                             Rn, tn, (H, W), f, dsc)
        if cov < 0.5:
            continue
        diff = (im.astype(np.float32) - ref)
        psnr = 10 * np.log10(255**2 / max((diff ** 2).mean(), 1e-9))
        results.append((psnr, order, mode, cname, f, dsc, cov))
    results.sort(reverse=True)
    for r in results[:5]:
        print(f"psnr={r[0]:.2f} cov={r[6]:.2f} order={r[1]} mode={r[2]} cam={r[3]} f={r[4]:.0f} dsc={r[5]}")
    if not results:
        print("ALL CONVENTIONS FAILED (cov<0.5)"); return
    _, order, mode, cname, f, dsc, _ = results[0]
    Rc = cams[cname]

    def pose_of(i):
        R = quat_to_R(atts[i], order) @ Rc.T
        t = poss[i]
        if mode == "c2w":
            R = R.T
            t = -R @ t
        return R, t
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    print(f"chosen: order={order} mode={mode} cam={cname} f={f:.0f} dsc={dsc}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    src_idx = list(range(max(0, mid - 6), min(n, mid + 7)))
    poses = [pose_of(i) for i in src_idx]
    Rs = [p[0] for p in poses]
    ts = [p[1] for p in poses]
    Z0 = float(np.median(deps[mid]) * dsc)
    px2world = Z0 / f

    for lvl, p in LEVELS.items():
        od = out / lvl
        (od / "frames").mkdir(parents=True, exist_ok=True)
        gt = {"fps": args.fps, "intrinsics": {"fx": f, "fy": f,
               "cx": W / 2, "cy": H / 2}, "frames": [], "profile": p,
              "depth_scale": dsc, "source_traj": args.traj}
        covs = []
        for i in range(args.clip_len):
            t = i / args.fps
            ang = {a: math.radians(p["rates"].get(a, 0) * t +
                   p["gust"].get(a, 0) * math.sin(2 * math.pi *
                   p["hz"].get(a, 0) * t)) for a in ("roll", "pitch", "yaw")}
            Rd = rotvec(ang["roll"], ang["pitch"], ang["yaw"])
            Ax, Ay = p["amp_px"]
            u_px = (Ax * math.sin(2 * math.pi * t / p["period"]),
                    Ay * math.sin(2 * math.pi * t / p["period"] * 0.7 + 1.1))
            # camera-frame offsets applied to anchor pose
            Rv = Rd @ Rs[len(Rs) // 2]
            tv = ts[len(ts) // 2] + Rv[:, 0] * (-u_px[0] * px2world) + \
                Rv[:, 1] * (-u_px[1] * px2world)
            im, cov = warp_multi([frames[j] for j in src_idx],
                                 [deps[j] for j in src_idx],
                                 K, Rs, ts, Rv, tv, (H, W), f, dsc)
            covs.append(cov)
            cv2.imwrite(str(od / "frames" / f"{i+1:07d}.jpg"), im,
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            gt["frames"].append({"i": i, "t": t, "R": Rv.tolist(),
                                 "t_world": list(map(float, tv)),
                                 "u_px": [round(v, 1) for v in u_px],
                                 "coverage": round(cov, 3)})
        gt["coverage_min"] = round(min(covs), 3)
        gt["coverage_mean"] = round(float(np.mean(covs)), 3)
        (od / "ego_gt.json").write_text(json.dumps(gt, indent=1))
        print(f"rendered {lvl}: cov min {min(covs):.2f} mean {np.mean(covs):.2f}")
    print("done ->", args.out)


if __name__ == "__main__":
    main()
