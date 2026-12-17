#!/usr/bin/env python3
"""Stage B: render virtual ego-motion trajectories from a VGGT dump.

Pure-torch layered point splatting (no gsplat dependency):
  points = union of per-view point maps (VGGT world frame) + source colors
  camera convention auto-detected by re-rendering an original view
  virtual traj: anchor pose x designed Delta pose (rotation + translation)
  GT = designed Delta (exact by construction)

Modes:
  --selftest  re-render original views, print PSNR, save comparison jpg
  --render    render dose-level clips (L0 hover / L2 pan / L3 pan+yaw+gust)
"""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch


def load_dump(path):
    d = torch.load(path, map_location="cpu", weights_only=False)
    keys = list(d.keys())
    pose_key = next((k for k in ("camera_pose", "camera_poses", "pose_enc",
                                 "extrinsic", "extrinsics", "pose") if k in d), None)
    pts_key = next((k for k in ("world_points", "point_map", "point_maps",
                                "points3d") if k in d), None)
    print("dump keys:", [k for k in keys if k not in ("files", "hw")])
    print("pose:", pose_key, tuple(d[pose_key].shape) if pose_key else None,
          "| pts:", pts_key, tuple(d[pts_key].shape) if pts_key else None)
    return d, pose_key, pts_key


def decode_pose_enc(repo_path, enc, hw):
    """pose_enc (1,S,9) -> extrinsics (S,4,4) w2c, focal (S,2)."""
    import sys
    sys.path.insert(0, repo_path)
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    extri, intri = pose_encoding_to_extri_intri(enc, image_size_hw=hw)
    S = extri.shape[1]
    E = torch.eye(4).unsqueeze(0).repeat(S, 1, 1)
    E[:, :3, :] = extri[0]
    return E, intri[0, :, :2, :2]  # K 2x2


def build_points(d, pts_key, sub=1):
    """Union point cloud with colors from source frames."""
    pm = d[pts_key].float()              # (1,S,H,W,3) or (S,H,W,3)
    if pm.dim() == 5:
        pm = pm[0]
    S, H, W, _ = pm.shape
    cols = []
    for f in d["files"]:
        im = cv2.imread(f)
        im = cv2.resize(im, (W, H))
        cols.append(torch.from_numpy(im.astype(np.float32) / 255.0))
    cols = torch.stack(cols)                       # (S,H,W,3) BGR
    m = pm.norm(dim=-1) > 1e-4
    for ck in ("world_points_conf", "depth_conf", "uncertainty"):
        if ck in d:
            conf = d[ck].float()
            if conf.dim() == 4:
                conf = conf[0]
            thr = torch.quantile(conf.flatten().float()[::7], 0.25)
            m = m & (conf > thr)
            print(f"conf filter {ck}: keep {float((m).float().mean()):.2f}")
            break
    sel = m[:, ::sub, ::sub]
    pts = pm[:, ::sub, ::sub][sel]                 # (N,3)
    rgb = cols[:, ::sub, ::sub][sel][:, [2, 1, 0]]  # to RGB
    keep = torch.randperm(len(pts))[:4000000]
    return pts[keep].cuda(), rgb[keep].cuda()


def proj(points, K, w2c):
    R, t = w2c[:3, :3], w2c[:3, 3]
    Xc = points @ R.T + t
    z = Xc[:, 2]
    good = z > 1e-3
    uv = Xc[:, :2] / z.clamp_min(1e-6).unsqueeze(1)
    uv = uv * torch.tensor([K[0, 0], K[1, 1]], device=uv.device) + \
        torch.tensor([K[0, 2], K[1, 2]], device=uv.device)
    return uv, z, good


def splat(points, rgb, K, w2c, W, H, layers=24, splash=1):
    uv, z, good = proj(points, K, w2c)
    uv, z, rgb = uv[good], z[good], rgb[good]
    if z.numel() < 1000:  # wrong convention / empty view
        blank = np.zeros((H, W, 3), np.uint8)
        return blank, 0.0
    zi = (z / z.max() * (layers - 1)).long()
    px = uv[:, 0].round().long()
    py = uv[:, 1].round().long()
    inb = (px >= splash) & (px < W - splash) & (py >= splash) & (py < H - splash)
    px, py, zi, rgb = px[inb], py[inb], zi[inb], rgb[inb]
    # composite back-to-front: far layers first
    img = torch.zeros(H, W, 3, device="cuda")
    acc = torch.zeros(H, W, device="cuda")
    for l in range(layers - 1, -1, -1):
        m = zi == l
        if not m.any():
            continue
        w = torch.ones(m.sum(), device="cuda")
        idx = (py[m] * W + px[m])
        csum = torch.zeros(H * W, 3, device="cuda")
        csum.index_add_(0, idx, rgb[m])
        cnt = torch.zeros(H * W, device="cuda")
        cnt.index_add_(0, idx, w)
        cnt = cnt.view(H, W)
        lay = (csum.view(H, W, 3) / cnt.clamp_min(1).unsqueeze(-1))
        msk = (cnt > 0).float().unsqueeze(-1)
        img = img * (1 - msk) + lay * msk
        acc = torch.maximum(acc, (cnt > 0).float())
    out = (img.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    out = cv2.GaussianBlur(out, (3, 3), 0)
    return cv2.cvtColor(out, cv2.COLOR_RGB2BGR), acc.mean().item()


def try_conventions(points, rgb, poses, K, files, W, H):
    """Auto-detect pose convention by re-rendering original views."""
    F3 = torch.tensor([[1., 0, 0], [0, -1., 0], [0, 0, -1.]],
                      device=poses.device)

    def to_w2c_cv(P):            # already w2c, OpenCV
        return P

    def to_w2c_gl(P):            # w2c but OpenGL camera axes
        P = P.clone()
        P = torch.cat([torch.cat([F3 @ P[:, :3, :3], (F3 @ P[:, :3, 3].unsqueeze(-1))], -1),
                       P[:, 3:4, :]], 1)
        return P

    def to_w2c_inv(P):           # P is c2w (OpenCV)
        return torch.linalg.inv(P)

    best = (None, -1e9)
    for name, fn in (("opencv-w2c", to_w2c_cv), ("opengl-w2c", to_w2c_gl),
                     ("c2w-inverse", to_w2c_inv)):
        psnrs, covs = [], []
        for i in (0, len(files) // 2, len(files) - 1):
            im, cov = splat(points, rgb, K, fn(poses[i:i + 1])[0], W, H)
            ref = cv2.resize(cv2.imread(files[i]), (W, H))
            psnrs.append(10 * np.log10(1.0 / max(((im.astype(np.float32) / 255 -
                      ref.astype(np.float32) / 255) ** 2).mean(), 1e-9)))
            covs.append(cov)
        sc = float(np.mean(psnrs)) + 10 * float(np.mean(covs))
        print(f"convention {name}: psnr {np.mean(psnrs):.2f} cov {np.mean(covs):.2f}")
        if sc > best[1]:
            best = (fn, sc)
    return best[0]


def rotvec(wx, wy, wz):
    v = torch.tensor([wx, wy, wz], dtype=torch.float64)
    th = v.norm()
    if th < 1e-12:
        return torch.eye(3, dtype=torch.float64)
    k = v / th
    Kx = torch.tensor([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]],
                      dtype=torch.float64)
    return torch.eye(3, dtype=torch.float64) + math.sin(th) * Kx + \
        (1 - math.cos(th)) * (Kx @ Kx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="both", choices=["selftest", "render", "both"])
    ap.add_argument("--clip-len", type=int, default=80)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--repo-path", default="/data/egomatch_work/repos/vggt")
    args = ap.parse_args()

    d, pose_key, pts_key = load_dump(args.dump)
    S = len(d["files"])
    H, W = d.get("hw", [388, 518])
    if pose_key == "pose_enc":
        poses, focal = decode_pose_enc(args.repo_path, d["pose_enc"].float(),
                                        (H, W))
        fx = float(focal[:, 0, 0].mean())
        print(f"decoded focal fx = {fx:.1f}px")
    else:
        poses = d[pose_key].float()
        if poses.dim() == 3 and poses.shape[-2:] == (3, 4):
            p = torch.eye(4).unsqueeze(0).repeat(S, 1, 1)
            p[:, :3, :] = poses
            poses = p
        fx = W * 0.7
    K = np.array([[fx, 0, W / 2], [0, fx, H / 2], [0, 0, 1]])
    poses = poses.cuda()

    points, rgb = build_points(d, pts_key)
    print(f"points: {tuple(points.shape)}")

    conv = try_conventions(points, rgb, poses, K, d["files"], W, H)

    if args.mode in ("selftest", "both"):
        outdir = Path(args.out); outdir.mkdir(parents=True, exist_ok=True)
        i = S // 2
        im, cov = splat(points, rgb, K, conv(poses[i:i + 1])[0], W, H)
        cv2.imwrite(str(outdir / "selftest_view.jpg"), im)
        print(f"selftest saved (coverage {cov:.2f})")

    if args.mode in ("render", "both"):
        anchor = conv(poses[S // 2: S // 2 + 1])[0].cpu().numpy()
        outdir = Path(args.out)
        f = fx
        # scene scale: mean depth of scene from anchor camera
        ctr = points.mean(dim=0).cpu().numpy()
        Z0 = float(np.linalg.norm(anchor[:3, 3] - ctr))
        px2world = Z0 / f
        print(f"scene scale: Z0={Z0:.3f} fx={f:.1f} -> 1px = {px2world:.5f} world units")
        # bounded sweep trajectories: u(t) = A*sin(2pi t/T), stays in coverage
        # peak velocity = 2*pi*A/T (px/s equivalent) -- dose knob
        levels = {
            "L0_hover": dict(rates=dict(), gust=dict(), hz=dict(),
                             amp_px=(0, 0), period=6.0),
            "L1_sweep_mild": dict(rates={"yaw": 5}, gust={"yaw": 1.0},
                                  hz={"yaw": 1.0}, amp_px=(90, 25), period=6.0),
            "L2_sweep_mod": dict(rates={"yaw": 10}, gust={"yaw": 2.0},
                                 hz={"yaw": 1.5}, amp_px=(150, 40), period=4.0),
            "L3_sweep_strong": dict(rates={"yaw": 20}, gust={"yaw": 3.5},
                                    hz={"yaw": 2.5}, amp_px=(200, 55), period=3.0),
        }
        for lvl in levels.values():
            lvl["peak_px_s"] = round(2 * math.pi * max(lvl["amp_px"]) /
                                     lvl["period"], 1)
        gt_all = {}
        for lvl, p in levels.items():
            od = outdir / lvl
            (od / "frames").mkdir(parents=True, exist_ok=True)
            gt = {"fps": args.fps, "intrinsics": {"fx": f, "fy": f,
                   "cx": W / 2, "cy": H / 2}, "frames": [],
                   "profile": {k: v for k, v in p.items() if k != "trans"}}
            covs = []
            for i in range(args.clip_len):
                t = i / args.fps
                ang = {a: math.radians(p["rates"].get(a, 0) * t +
                        p["gust"].get(a, 0) * math.sin(2 * math.pi *
                        p["hz"].get(a, 0) * t)) for a in ("roll", "pitch", "yaw")}
                R = rotvec(ang["roll"], ang["pitch"], ang["yaw"])
                Ax, Ay = p["amp_px"]
                u_px = (Ax * math.sin(2 * math.pi * t / p["period"]),
                        Ay * math.sin(2 * math.pi * t / p["period"] * 0.7 + 1.1))
                u = (u_px[0] * px2world, u_px[1] * px2world)
                T = np.eye(4); T[:3, :3] = R; T[0, 3], T[1, 3] = u
                w2c = torch.from_numpy(T).float() @ torch.from_numpy(anchor).float()
                im, cov = splat(points, rgb, K, w2c.cuda(), W, H)
                cv2.imwrite(str(od / "frames" / f"{i+1:07d}.jpg"), im)
                covs.append(cov)
                gt["frames"].append({"i": i, "t": t,
                                     "R": R.tolist(), "u_px": [round(v, 1) for v in u_px],
                                     "u_world": [round(v, 5) for v in u],
                                     "coverage": round(cov, 3)})
            gt["coverage_min"] = round(min(covs), 3)
            gt["coverage_mean"] = round(float(np.mean(covs)), 3)
            (od / "ego_gt.json").write_text(json.dumps(gt, indent=1))
            gt_all[lvl] = "ok"
            print(f"rendered {lvl}: cov min {min(covs):.2f} mean {np.mean(covs):.2f}")
        print("done ->", args.out)


if __name__ == "__main__":
    main()
