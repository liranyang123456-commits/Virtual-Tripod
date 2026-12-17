#!/usr/bin/env python3
"""DIBR ego-motion injection on Dronescapes RGBD (depth-based rendering).

Source frame RGB + per-pixel depth -> designed virtual ego trajectory ->
forward-warp with z-buffer (2x2 splat), small-hole inpaint, validity mask.
Textures are bilinearly inherited from the ORIGINAL image -> sharp, no
reconstruction blur. GT = designed pose (exact by construction).
"""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch


def rotvec(wx, wy, wz):
    v = np.array([wx, wy, wz], np.float64)
    th = np.linalg.norm(v)
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * (Kx @ Kx)


def forward_warp(img, depth, K, R, t, out_hw):
    """Warp source pixels to virtual camera (R,t). Returns rgb, valid mask."""
    H, W = img.shape[:2]
    ys, xs = torch.meshgrid(torch.arange(H, dtype=torch.float32),
                            torch.arange(W, dtype=torch.float32), indexing="ij")
    u = torch.stack([xs + 0.5, ys + 0.5], -1).reshape(-1, 2).cuda()
    d = torch.from_numpy(depth.astype(np.float32)).reshape(-1, 1).cuda()
    rgb = torch.from_numpy(img.astype(np.float32)).reshape(-1, 3).cuda()
    Kd = torch.from_numpy(K.astype(np.float32)).cuda()
    X = (u - Kd[:2, 2].unsqueeze(0)) / Kd[0, 0]
    X = torch.cat([X * d, d], -1)                    # (N,3) cam coords
    Rt = torch.from_numpy(R.astype(np.float32)).cuda()
    tt = torch.from_numpy(t.astype(np.float32)).cuda()
    Xc = X @ Rt.T + tt
    z = Xc[:, 2]
    good = z > 1e-3
    up = Xc[:, :2] / z.clamp_min(1e-6).unsqueeze(1) * Kd[0, 0] + \
        Kd[:2, 2].unsqueeze(0)
    Ho, Wo = out_hw
    px = up[:, 0].round().long()
    py = up[:, 1].round().long()
    inb = good & (px >= 0) & (px < Wo) & (py >= 0) & (py < Ho)
    px, py, z, rgb = px[inb], py[inb], z[inb], rgb[inb]
    flat = py * Wo + px
    # z-buffer via ordered assignment: write far-to-near, nearest wins
    img_out = torch.zeros(Ho * Wo, 3, device="cuda")
    nbuf = torch.zeros(Ho * Wo, dtype=torch.bool, device="cuda")
    for dx, dy in ((0, 0), (1, 0), (0, 1), (-1, 0), (0, -1)):
        q = ((py + dy).clamp(0, Ho - 1)) * Wo + ((px + dx).clamp(0, Wo - 1))
        order = torch.argsort(z, descending=True)   # far first, near overwrites
        img_out[q[order]] = rgb[order]
        nbuf[q[order]] = True
    img_out = img_out.view(Ho, Wo, 3).clamp(0, 255).cpu().numpy().astype(np.uint8)
    valid = nbuf.view(Ho, Wo).cpu().numpy().astype(np.uint8) * 255
    return img_out, valid


def fill_holes(img, valid):
    holes = (valid == 0).astype(np.uint8)
    n = int(holes.sum())
    if n == 0:
        return img, valid
    if n < 0.05 * holes.size:  # small: inpaint
        out = cv2.inpaint(img, holes, 3, cv2.INPAINT_TELEA)
        return out, np.maximum(valid, (holes & 1) * 0 | valid)
    # medium: dilate-fill from boundaries
    kernel = np.ones((5, 5), np.uint8)
    grown = cv2.dilate(img, kernel, iterations=3)
    out = np.where(holes[:, :, None] > 0, grown, img)
    return out, valid


LEVELS = {
    "L0_hover": dict(rates=dict(), gust=dict(), hz=dict(),
                     amp_px=(0, 0), period=6.0),
    "L1_sweep_mild": dict(rates={"yaw": 5}, gust={"yaw": 1.0},
                          hz={"yaw": 1.0}, amp_px=(70, 20), period=6.0),
    "L2_sweep_mod": dict(rates={"yaw": 10}, gust={"yaw": 2.0},
                         hz={"yaw": 1.5}, amp_px=(120, 35), period=4.0),
    "L3_sweep_strong": dict(rates={"yaw": 18}, gust={"yaw": 3.5},
                            hz={"yaw": 2.5}, amp_px=(160, 50), period=3.0),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rgb", required=True, help="rgb npz file (mid frame)")
    ap.add_argument("--depth", required=True, help="depth npz file")
    ap.add_argument("--out", required=True)
    ap.add_argument("--clip-len", type=int, default=80)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--focal-ratio", type=float, default=0.7)
    ap.add_argument("--levels", default="L0_hover,L2_sweep_mod,L3_sweep_strong")
    args = ap.parse_args()

    zr = np.load(args.rgb)
    key = zr.files[0]
    rgb = zr[key]
    if rgb.dtype != np.uint8:
        rgb = (rgb * (255.0 / max(rgb.max(), 1e-6))).clip(0, 255).astype(np.uint8)
    if rgb.ndim == 3 and rgb.shape[-1] == 3 and rgb.shape[0] < rgb.shape[-1]:
        pass
    zd = np.load(args.depth)
    keyd = zd.files[0]
    depth = zd[keyd]
    if depth.ndim == 3:
        depth = depth.squeeze(-1)
    print("rgb", rgb.shape, rgb.dtype, "| depth", depth.shape, depth.dtype,
          "range", float(np.nanmin(depth)), float(np.nanmax(depth)))
    H, W = depth.shape
    if rgb.shape[:2] != (H, W):
        rgb = cv2.resize(rgb, (W, H))
    depth = np.nan_to_num(depth, nan=float(np.nanmedian(depth)),
                          posinf=float(np.nanmedian(depth)))
    f = args.focal_ratio * W
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    # world scale: median depth
    Z0 = float(np.median(depth))
    px2world = Z0 / f

    out = Path(args.out)
    for lvl in args.levels.split(","):
        p = LEVELS[lvl]
        od = out / lvl
        (od / "frames").mkdir(parents=True, exist_ok=True)
        (od / "masks").mkdir(parents=True, exist_ok=True)
        gt = {"fps": args.fps, "intrinsics": {"fx": f, "fy": f,
               "cx": W / 2, "cy": H / 2}, "frames": [],
              "profile": {k: v for k, v in p.items()},
              "peak_px_s": round(2 * math.pi * max(p["amp_px"]) / p["period"], 1)}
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
            tvec = np.array([-u_px[0] * px2world, -u_px[1] * px2world, 0.0])
            im, valid = forward_warp(rgb, depth, K, R, tvec, (H, W))
            im_f, _ = fill_holes(im, valid)
            cov = float((valid > 0).mean())
            covs.append(cov)
            cv2.imwrite(str(od / "frames" / f"{i+1:07d}.jpg"), im_f,
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            gt["frames"].append({"i": i, "t": t, "R": R.tolist(),
                                 "u_px": [round(v, 1) for v in u_px],
                                 "coverage": round(cov, 3)})
        gt["coverage_min"] = round(min(covs), 3)
        gt["coverage_mean"] = round(float(np.mean(covs)), 3)
        (od / "ego_gt.json").write_text(json.dumps(gt, indent=1))
        print(f"rendered {lvl}: cov min {min(covs):.2f} mean {np.mean(covs):.2f}")
    print("done ->", args.out)


if __name__ == "__main__":
    main()
