#!/usr/bin/env python3
"""Mosaic-canvas ego-motion injection (v3).

Fixes v2's visual problems:
  - builds a REAL-TEXTURE large canvas by stitching a source sequence
    (pairwise homographies, feathered blending) -> virtual camera can
    translate AND rotate inside it: content pans like a real UAV, no
    replicate garbage borders while trajectory stays in bounds;
  - emits per-frame valid masks; evaluation uses them;
  - GT is exact by construction (the homography we apply IS the GT).

Canvas model (documented assumption): near-nadir aerial view, inter-frame
mapping approximated by homography H_i (plane-induced); virtual frame at
time t:  H_v(t) = T(u_t) · K R_t K⁻¹   (in-plane translation + rotation)
rendered by warping the canvas. GT = {R_t, u_t}.

Usage:
  python3 ego_inject_canvas.py --seq-dir <sequence_dir> --ann <ann.txt> \
      --out <outdir> [--fps 10] [--clip-len 80] [--focal-ratio 0.7]
"""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

AXES = ("roll", "pitch", "yaw")


def rodrigues(wx, wy, wz):
    return cv2.Rodrigues(np.array([wx, wy, wz], dtype=np.float64))[0]


class EgoProfile:
    def __init__(self, rates, gust_amp, gust_hz, trans_px_s, seed=0):
        self.rates, self.gust_amp, self.gust_hz = rates, gust_amp, gust_hz
        self.trans = trans_px_s          # (vx, vy) px/s in canvas coords
        self.phases = {a: (seed * 1.7 + i) * 2.399 for i, a in enumerate(AXES)}

    def ang_deg(self, axis, t):
        base = self.rates.get(axis, 0.0) * t
        A, f = self.gust_amp.get(axis, 0.0), self.gust_hz.get(axis, 0.0)
        return base + (A * math.sin(2 * math.pi * f * t + self.phases[axis])
                       if f > 0 else 0.0)

    def rot_t(self, t):
        w = {a: math.radians(self.ang_deg(a, t)) for a in AXES}
        R = np.eye(3)
        for ax, vec in (("roll", (1., 0., 0.)), ("pitch", (0., 1., 0.)),
                        ("yaw", (0., 0., 1.))):
            th = w[ax]
            if abs(th) > 1e-9:
                R = rodrigues(*(th * c for c in vec)) @ R
        return R

    def u_t(self, t):
        vx, vy = self.trans
        # gentle sinusoidal modulation on translation for gust realism
        gx = 0.15 * vx * math.sin(2 * math.pi * 0.5 * t)
        gy = 0.15 * vy * math.sin(2 * math.pi * 0.7 * t + 1.3)
        return (vx * t + gx, vy * t + gy)


def quat_of(R):
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    if w > 1e-6:
        x = (R[2, 1] - R[1, 2]) / (4 * w)
        y = (R[0, 2] - R[2, 0]) / (4 * w)
        z = (R[1, 0] - R[0, 1]) / (4 * w)
    else:
        x = math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2
        y = (R[1, 0] + R[0, 1]) / (4 * x)
        z = (R[2, 0] + R[0, 2]) / (4 * x)
    return [w, x, y, z]


# ---------------- canvas construction ----------------
def pairwise_homography(imga, imgb, init=None):
    """Estimate H: imga -> imgb via ECC (enhanced correlation) on grayscale."""
    ga = cv2.cvtColor(imga, cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(imgb, cv2.COLOR_BGR2GRAY)
    ga = cv2.GaussianBlur(ga, (5, 5), 0)
    gb = cv2.GaussianBlur(gb, (5, 5), 0)
    H0 = init if init is not None else np.eye(3, dtype=np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5)
    try:
        _, H = cv2.findTransformECC(ga, gb, H0, cv2.MOTION_HOMOGRAPHY,
                                    crit, None, 5)
        return H.astype(np.float64)
    except cv2.error:
        return None


def build_canvas(seq_dir: Path, step=2, max_frames=90):
    """Stitch sequence into one canvas; return canvas, H_ref->canvas, frame size."""
    files = sorted(seq_dir.glob("*.jpg"))
    idxs = list(range(0, len(files), step))[:max_frames]
    ref = idxs[len(idxs) // 2]
    imgs = {i: cv2.imread(str(files[i])) for i in idxs}
    Hf, Wf = imgs[ref].shape[:2]

    # chain pairwise H forward/backward to reference
    Hto = {ref: np.eye(3)}
    for k in range(ref + step, idxs[-1] + 1, step):
        H = pairwise_homography(imgs[k - step], imgs[k], Hto[k - step])
        if H is None:
            break
        Hto[k] = Hto[k - step] @ np.linalg.inv(H)  # k -> ref
    for k in range(ref - step, idxs[0] - 1, -step):
        H = pairwise_homography(imgs[k + step], imgs[k], np.linalg.inv(Hto[k + step]))
        if H is None:
            break
        Hto[k] = Hto[k + step] @ H

    # canvas bbox
    corners = np.array([[0, 0], [Wf, 0], [Wf, Hf], [0, Hf]], np.float32)
    allc = []
    for k, H in Hto.items():
        c = cv2.perspectiveTransform(corners.reshape(-1, 1, 2), H).reshape(-1, 2)
        allc.append(c)
    allc = np.vstack(allc)
    x0, y0 = np.floor(allc.min(axis=0)).astype(int)
    x1, y1 = np.ceil(allc.max(axis=0)).astype(int)
    Wc, Hc = x1 - x0, y1 - y0
    Toff = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64)

    acc = np.zeros((Hc, Wc, 3), np.float64)
    wacc = np.zeros((Hc, Wc), np.float64)
    # feathered weight (distance-transform-ish: simple center gaussian)
    yy, xx = np.mgrid[0:Hf, 0:Wf]
    wgt = 1.0 - 0.9 * np.hypot((xx - Wf / 2) / (Wf / 2), (yy - Hf / 2) / (Hf / 2))
    wgt = np.clip(wgt, 0.05, 1.0).astype(np.float32)
    for k in sorted(Hto):
        H = Toff @ Hto[k]
        wimg = cv2.warpPerspective(imgs[k], H, (Wc, Hc))
        w = cv2.warpPerspective(wgt, H, (Wc, Hc))
        m = w > 1e-3
        acc[m] += wimg[m] * w[m][:, None]
        wacc[m] += w[m]
    canvas = (acc / np.maximum(wacc, 1e-6)[:, :, None]).astype(np.uint8)
    return canvas, Toff @ Hto[ref], (Hf, Wf), ref


def canvas_valid(canvas):
    g = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    return (g > 0).astype(np.uint8)  # stitched regions are non-black


# ---------------- clip rendering ----------------
def render_clip_canvas(canvas, H_ref2canvas, fsize, out_dir, profile, K,
                       fps, n_frames, start_frac=0.5):
    out_dir = Path(out_dir)
    (out_dir / "frames").mkdir(parents=True, exist_ok=True)
    (out_dir / "masks").mkdir(parents=True, exist_ok=True)
    Hf, Wf = fsize
    Hc, Wc = canvas.shape[:2]
    gt = {"fps": fps, "n_frames": n_frames,
          "intrinsics": {"fx": K[0, 0], "fy": K[1, 1], "cx": K[0, 2], "cy": K[1, 2],
                         "note": "assumed pinhole defining injected rotation"},
          "profile": {"rates_deg_s": profile.rates,
                      "gust_amp_deg": profile.gust_amp,
                      "gust_hz": profile.gust_hz,
                      "trans_px_s": profile.trans},
          "frames": []}
    # choose start center: canvas center shifted by start_frac of drift budget
    ctr = np.array([Wc, Hc]) / 2
    span_x = profile.trans[0] * n_frames / fps
    span_y = profile.trans[1] * n_frames / fps
    start = np.array([Wf / 2, Hf / 2])
    if H_ref2canvas is not None:
        p = H_ref2canvas @ np.array([start[0], start[1], 1])
        start = p[:2] / p[2]
    start = start - np.array([span_x, span_y]) / 2
    for i in range(n_frames):
        t = i / fps
        R = profile.rot_t(t)
        u = profile.u_t(t)
        Hrot = K @ R @ np.linalg.inv(K)
        T = np.array([[1, 0, start[0] + u[0]], [0, 1, start[1] + u[1]],
                      [0, 0, 1]], np.float64)
        Hcanv = T @ Hrot                      # cam -> canvas
        Hw = np.linalg.inv(Hcanv)              # canvas -> cam(frame)
        frame = cv2.warpPerspective(canvas, Hw, (Wf, Hf),
                                    flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_CONSTANT,
                                    borderValue=(0, 0, 0))
        mask = cv2.warpPerspective(np.full((Hc, Wc), 255, np.uint8), Hw,
                                   (Wf, Hf), flags=cv2.INTER_NEAREST)
        # erode mask 5px to drop canvas seams at edges
        mask = cv2.erode(mask, np.ones((5, 5), np.uint8))
        cv2.imwrite(str(out_dir / "frames" / f"{i+1:07d}.jpg"), frame,
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(str(out_dir / "masks" / f"{i+1:07d}.png"), mask)
        gt["frames"].append({"i": i, "t": round(t, 4), "R": R.tolist(),
                             "u_px": [round(u[0] + start[0], 2),
                                      round(u[1] + start[1], 2)],
                             "quat_wxyz": quat_of(R)})
    (out_dir / "ego_gt.json").write_text(json.dumps(gt, indent=1))
    return out_dir


DOSE = {
    "L0_none":    (dict(), dict(), dict(), (0, 0)),
    "L1_mild":    ({"yaw": 3}, {"yaw": 0.8}, {"yaw": 1.0}, (25, 0)),
    "L2_mod":     ({"yaw": 8}, {"yaw": 2.0}, {"yaw": 1.5}, (70, 15)),
    "L3_severe":  ({"yaw": 20, "pitch": 6}, {"yaw": 3, "pitch": 1.5},
                   {"yaw": 2.0, "pitch": 1.5}, (140, 30)),
    "L4_extreme": ({"yaw": 40}, {"yaw": 5, "roll": 2}, {"yaw": 3.0},
                   (220, 50)),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--clip-len", type=int, default=80)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--focal-ratio", type=float, default=0.7)
    ap.add_argument("--levels", default="L0_none,L2_mod,L3_severe,L4_extreme")
    args = ap.parse_args()

    seq_dir = Path(args.seq_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    canvas, Href, fsize, ref_idx = build_canvas(seq_dir)
    cv2.imwrite(str(out / "canvas.jpg"), canvas,
                [cv2.IMWRITE_JPEG_QUALITY, 85])
    Hf, Wf = fsize
    f = args.focal_ratio * Wf
    K = np.array([[f, 0, Wf / 2], [0, f, Hf / 2], [0, 0, 1]])
    meta = {"canvas": {"w": canvas.shape[1], "h": canvas.shape[0],
                       "ref_frame": ref_idx},
            "levels": {}}
    for lvl in args.levels.split(","):
        rates, amp, hz, trans = DOSE[lvl]
        prof = EgoProfile(rates, amp, hz, trans)
        render_clip_canvas(canvas, Href, fsize, out / lvl, prof, K,
                           args.fps, args.clip_len)
        meta["levels"][lvl] = {"rates": rates, "trans_px_s": trans}
        print("rendered", lvl, flush=True)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print("done ->", out)


if __name__ == "__main__":
    main()
