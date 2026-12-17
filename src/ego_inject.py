#!/usr/bin/env python3
"""Ego-motion injection on real aerial frames -> synthetic clips with exact motion GT.

v2: ROI-localized object warps + multiprocessing across clips.

Geometry (rotation-only, depth-free and EXACT):
  camera rotated by R between frames induces H = K R K^-1, independent of depth.
  We DESIGN the angular-velocity profile (mean rates + sinusoidal gust),
  so injected ego-motion is GT by construction. Static objects ride along
  with H; moving objects get an extra designed pixel drift (motion GT).
"""
import argparse
import json
import math
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

AXES = ("roll", "pitch", "yaw")


def rodrigues(wx, wy, wz):
    return cv2.Rodrigues(np.array([wx, wy, wz], dtype=np.float64))[0]


class EgoProfile:
    def __init__(self, rates, gust_amp, gust_hz, seed=0):
        self.rates, self.gust_amp, self.gust_hz = rates, gust_amp, gust_hz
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


def load_boxes(ann_file, frame_id):
    out = []
    if not ann_file.exists():
        return out
    for ln in ann_file.read_text().splitlines():
        f = ln.strip().split(",")
        if len(f) < 8 or int(f[0]) != frame_id:
            continue
        x, y, w, h = (float(f[2]), float(f[3]), float(f[4]), float(f[5]))
        cat = int(f[7])
        if cat in (0, 11) or w <= 0 or h <= 0:
            continue
        out.append({"tid": int(f[1]), "box": (x, y, w, h), "cat": cat})
    return out


def warp_box(H, box):
    x, y, w, h = box
    pts = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]],
                   dtype=np.float32).reshape(-1, 1, 2)
    wp = cv2.perspectiveTransform(pts, H).reshape(-1, 2)
    xa, ya = wp.min(axis=0)
    xb, yb = wp.max(axis=0)
    return float(xa), float(ya), float(xb - xa), float(yb - ya)


def _obj_roi_warp(frame, patch, box, Ho, Ht_, Wt_):
    """Warp patch (source coords) into frame under Ho, ROI-localized."""
    x, y, w, h = box
    x0, y0 = int(max(0, x)), int(max(0, y))
    x1, y1 = int(min(Wt_, x + w)), int(min(Ht_, y + h))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return
    sub = patch[y0:y1, x0:x1]
    dx0, dy0, dw, dh = warp_box(Ho, (x0, y0, x1 - x0, y1 - y0))
    m = 12
    dx0, dy0 = int(max(0, dx0 - m)), int(max(0, dy0 - m))
    dx1, dy1 = int(min(Wt_, dx0 + dw + 2 * m)), int(min(Ht_, dy0 + dh + 2 * m))
    if dx1 - dx0 < 2 or dy1 - dy0 < 2:
        return
    Td = np.array([[1, 0, -dx0], [0, 1, -dy0], [0, 0, 1]], dtype=np.float64)
    Ts = np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1]], dtype=np.float64)
    M = Td @ Ho @ Ts
    roi = cv2.warpPerspective(sub, M, (dx1 - dx0, dy1 - dy0),
                              flags=cv2.INTER_LINEAR)
    mask = roi.any(axis=2)
    region = frame[dy0:dy1, dx0:dx1]
    region[mask] = roi[mask]


def render_clip(src_img, boxes0, out_dir, profile, K, fps, n_frames, drift):
    out_dir = Path(out_dir)
    (out_dir / "frames").mkdir(parents=True, exist_ok=True)
    (out_dir / "boxes").mkdir(parents=True, exist_ok=True)
    Ht_, Wt_ = src_img.shape[:2]
    gt = {"fps": fps, "n_frames": n_frames,
          "intrinsics": {"fx": K[0, 0], "fy": K[1, 1], "cx": K[0, 2], "cy": K[1, 2],
                         "note": "assumed pinhole defining the injected rotation"},
          "profile": {"rates_deg_s": profile.rates,
                      "gust_amp_deg": profile.gust_amp, "gust_hz": profile.gust_hz},
          "frames": []}
    for i in range(n_frames):
        t = i / fps
        R = profile.rot_t(t)
        H = K @ R @ np.linalg.inv(K)
        frame = cv2.warpPerspective(src_img, H, (Wt_, Ht_),
                                    flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REPLICATE)
        lines = []
        for b in boxes0:
            d = drift.get(b["tid"])
            if d is not None:
                T = np.array([[1, 0, d[0] * t], [0, 1, d[1] * t], [0, 0, 1]],
                             dtype=np.float64)
                Ho = H @ T
                _obj_roi_warp(frame, src_img, b["box"], Ho, Ht_, Wt_)
            else:
                Ho = H
            xb, yb, wb, hb = warp_box(Ho, b["box"])
            lines.append(f"{i+1},{b['tid']},{xb:.1f},{yb:.1f},{wb:.1f},"
                         f"{hb:.1f},1,{b['cat']},0,0")
        cv2.imwrite(str(out_dir / "frames" / f"{i+1:07d}.jpg"), frame,
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        (out_dir / "boxes" / f"{i+1:07d}.txt").write_text("\n".join(lines))
        gt["frames"].append({"i": i, "t": round(t, 4), "R": R.tolist(),
                             "quat_wxyz": quat_of(R)})
    (out_dir / "ego_gt.json").write_text(json.dumps(gt, indent=1))


DOSE_LEVELS = {
    "L0_none":    (dict(), dict(), dict()),
    "L1_mild":    ({"yaw": 4}, {"yaw": 1.0}, {"yaw": 1.0}),
    "L2_mod":     ({"yaw": 12}, {"yaw": 2.5, "roll": 1.0},
                   {"yaw": 1.5, "roll": 1.2}),
    "L3_severe":  ({"yaw": 30, "pitch": 15}, {"yaw": 4, "pitch": 2, "roll": 2},
                   {"yaw": 2.5, "pitch": 1.8, "roll": 2.0}),
    "L4_extreme": ({"yaw": 60, "roll": 30}, {"yaw": 6, "roll": 3, "pitch": 3},
                   {"yaw": 3, "roll": 2.5, "pitch": 2.5}),
}


def _job(args):
    seq_name, frame_path, ann_path, out_base, split, lvl, with_drift, K, fps, clip_len = args
    boxes = load_boxes(ann_path, int(Path(frame_path).stem))
    if not boxes:
        return None
    img = cv2.imread(frame_path)
    if img is None:
        return None
    rates, amp, hz = DOSE_LEVELS[lvl]
    prof = EgoProfile(rates, amp, hz, seed=abs(hash(seq_name)) % 97)
    clip = Path(out_base) / split / seq_name / lvl
    render_clip(img, boxes, clip, prof, K, fps, clip_len, {})
    entry = {"split": split, "seq": seq_name, "level": lvl, "n_boxes": len(boxes)}
    if with_drift:
        rng = np.random.default_rng(abs(hash(seq_name + lvl)) % (2**31))
        drift = {b["tid"]: (float(rng.uniform(-15, 15)), float(rng.uniform(-8, 8)))
                 for b in boxes if rng.random() < 0.4}
        clipm = Path(out_base) / split / seq_name / (lvl + "_drift")
        render_clip(img, boxes, clipm, prof, K, fps, clip_len, drift)
        entry["level_drift"] = lvl + "_drift"
    return entry


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", default="val")
    ap.add_argument("--n-src-seqs", type=int, default=8)
    ap.add_argument("--clip-len", type=int, default=60)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--focal-ratio", type=float, default=0.7)
    ap.add_argument("--with-drift", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    src_root = Path(args.src_root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    probe = cv2.imread(str(next((src_root / "sequences").rglob("*.jpg"))))
    Ht_, Wt_ = probe.shape[:2]
    f = args.focal_ratio * Wt_
    K = np.array([[f, 0, Wt_ / 2], [0, f, Ht_ / 2], [0, 0, 1]])

    jobs = []
    for split in args.splits.split(","):
        for s in sorted((src_root / "sequences").iterdir())[:args.n_src_seqs]:
            if not s.is_dir():
                continue
            frames = sorted(s.glob("*.jpg"))
            if not frames:
                continue
            f0 = frames[len(frames) // 2]
            ann = src_root / "annotations" / f"{s.name}.txt"
            for lvl in DOSE_LEVELS:
                jobs.append((s.name, str(f0), ann, str(out), split, lvl,
                             args.with_drift, K, args.fps, args.clip_len))
    with Pool(args.workers) as p:
        catalog = [r for r in p.map(_job, jobs) if r]
    (out / "catalog.json").write_text(json.dumps(catalog, indent=1))
    print(f"done: {len(catalog)} clip entries -> {out/'catalog.json'}")


if __name__ == "__main__":
    main()
