"""Depth-to-depth reprojection consistency to nail Mid-Air conventions."""
import glob
import math

import cv2
import numpy as np
import h5py
import torch

ROOT = "/data/datasets/midair/Kite_training/cloudy"
TRAJ = "trajectory_3000"


def quat_to_R(q):
    w, x, y, z = q
    n = math.sqrt(w*w+x*x+y*y+z*z)
    w, x, y, z = w/n, x/n, y/n, z/n
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                     [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                     [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])


def rotvec(wx, wy, wz):
    v = np.array([wx, wy, wz]); th = np.linalg.norm(v)
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th)*Kx + (1-math.cos(th))*(Kx @ Kx)


colors = sorted(glob.glob(f"{ROOT}/color_left/{TRAJ}/*.JPEG"))[::5][:40]
depths = sorted(glob.glob(f"{ROOT}/depth/{TRAJ}/*.PNG"))[::5][:40]
h = h5py.File(f"{ROOT}/sensor_records.hdf5", "r")
g = h[TRAJ]
att = np.array(g["groundtruth"]["attitude"])
pos = np.array(g["groundtruth"]["position"])
rec = np.linspace(0, len(att)-1, len(colors)).round().astype(int)

H = W = 1024
f = 512.0
K = np.array([[f, 0, W/2], [0, f, H/2], [0, 0, 1]])
Kd = torch.from_numpy(K.astype(np.float32)).cuda()

ys, xs = torch.meshgrid(torch.arange(H, dtype=torch.float32),
                        torch.arange(W, dtype=torch.float32), indexing="ij")
u = torch.stack([xs+.5, ys+.5], -1).reshape(-1, 2).cuda()

mid, tgt = 20, 21
d0 = cv2.imread(depths[mid], cv2.IMREAD_UNCHANGED).astype(np.float32)
d1 = cv2.imread(depths[tgt], cv2.IMREAD_UNCHANGED).astype(np.float32)
d1g = torch.from_numpy(d1).cuda()

Rz90 = rotvec(0, 0, math.pi/2)
results = []
for cam_name, Rc in (("Rz90", Rz90), ("I", np.eye(3))):
    R0 = quat_to_R(att[rec[mid]]) @ Rc.T
    R1 = quat_to_R(att[rec[tgt]]) @ Rc.T
    for mode in ("c2w", "w2c"):
        if mode == "c2w":
            R0w, R1w = R0.T, R1.T
            t0 = -R0w @ pos[rec[mid]]
            t1 = -R1w @ pos[rec[tgt]]
        else:
            R0w, R1w = R0, R1
            t0, t1 = pos[rec[mid]], pos[rec[tgt]]
        Rrel = R1w @ np.linalg.inv(R0w)   # 0 -> 1
        trel = t1 - Rrel @ t0
        for dsc in (0.001, 0.01):
            for psc in (0.01, 0.1, 1.0):
                dd = torch.from_numpy(d0 * dsc).reshape(-1, 1).cuda()
                X = torch.cat([(u - Kd[:2, 2]) / f * dd, dd], -1)
                Rt = torch.from_numpy(Rrel.astype(np.float32)).cuda()
                tt = torch.from_numpy((trel * psc).astype(np.float32)).cuda()
                Xc = X @ Rt.T + tt
                z = Xc[:, 2]
                good = z > 1e-4
                up = (Xc[:, :2] / z.clamp_min(1e-6).unsqueeze(1)) * f + Kd[:2, 2]
                px = up[:, 0].round().long().clamp(0, W-1)
                py = up[:, 1].round().long().clamp(0, H-1)
                zi = z.clamp(min=float(d0.min()*dsc*0.5))
                warped_d = torch.full((H*W,), float("nan")).cuda()
                # nearest wins
                flat = (py * W + px)
                order = torch.argsort(zi)
                warped_d[flat[order]] = zi[order]
                warped_d = warped_d.view(H, W)
                ref_d = torch.from_numpy(d1 * dsc).cuda()
                m = torch.isfinite(warped_d) & (ref_d > 0)
                if m.sum() < 1000:
                    continue
                rel = ((warped_d[m] - ref_d[m]).abs() / ref_d[m].clamp_min(1e-6))
                med = rel.median().item()
                cov = m.float().mean().item()
                results.append((med, cov, cam_name, mode, dsc, psc))

results.sort()
for r in results[:8]:
    print(f"medrel={r[0]:.4f} cov={r[1]:.2f} cam={r[2]} mode={r[3]} dsc={r[4]} psc={r[5]}")
if not results:
    print("NO VALID COMBO")
