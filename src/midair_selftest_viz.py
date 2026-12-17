"""Visual self-test: warp mid->tgt with chosen convention, side-by-side vs real."""
import sys
sys.path.insert(0, "/data/work")
import cv2
import numpy as np
from midair_inject import (load_traj, quat_to_R, warp_multi, rotvec)

root = "/data/datasets/midair/Kite_training/cloudy"
traj = "trajectory_3000"
frames, deps, atts, poss, avs = load_traj(root, traj)
n = len(frames)
H, W = frames[0].shape[:2]
mid, tgt = n // 2, n // 2 + 1

# chosen convention from grid search
order, mode, cam_name, f, dsc = "xyzw", "c2w", "Ry90", 576.0, 0.1
Ry90 = rotvec(0, np.pi / 2, 0)
Rc = Ry90
R0 = quat_to_R(atts[mid], order) @ Rc.T
Rn = quat_to_R(atts[tgt], order) @ Rc.T
R0w, Rnw = R0.T, Rn.T
t0 = -R0w @ poss[mid]
tn = -Rnw @ poss[tgt]
K = np.array([[f, 0, W/2], [0, f, H/2], [0, 0, 1]])
im, cov = warp_multi([frames[mid]], [deps[mid]], K, [R0w], [t0], Rnw, tn,
                     (H, W), f, dsc)
print("cov", cov)
canvas = np.concatenate([im, frames[tgt]], axis=1)
canvas = cv2.resize(canvas, (1560, 512))
cv2.putText(canvas, "WARPED (mid->tgt)", (20, 40), 2, 1.0, (0, 255, 255), 2)
cv2.putText(canvas, "REAL tgt", (800, 40), 2, 1.0, (0, 255, 0), 2)
cv2.imwrite("/tmp/midair_selftest.jpg", canvas,
            [cv2.IMWRITE_JPEG_QUALITY, 92])
print("saved /tmp/midair_selftest.jpg")
