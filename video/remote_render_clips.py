#!/usr/bin/env python3
"""Remote A100 worker: render 8 full-HD (1920x1080, 30fps) dynamic sequence clips.

Uses 100% real frames from VisDrone2019-MOT and UAVDT-M, cached YOLO11l/OSNet
detections, cached warps/doses, and actual tracker outputs across 8 regimes:
  clip1_k1_turn.mp4          : VisDrone uav0000009_03358_v & uav0000297_00000_v (ByteTrack Off vs SOF vs UC-CMC)
  clip2_multitracker.mp4     : VisDrone uav0000249_02688_v & uav0000249_00001_v (2x2 BoT-SORT & TrackTrack Off vs UC-CMC)
  clip3_valcal_dense.mp4     : Val-calibrated reg1280 SOTA on dense small targets (uav0000088_00290_v & uav0000077_00720_v)
  clip4_cross_benchmark.mp4  : VisDrone vs UAVDT-M calm highway (M0203/M1001) vs UAVDT high-rel-dose (M0602/M0601)
  clip5_state_coupling.mp4   : Hybrid-SORT No CMC vs 4-Corner Generic AABB Collapse (-22.9 HOTA) vs Exact Similarity
  clip6_virtual_cam_L4.mp4   : 2x2 Virtual-Camera L4 injection (No CMC vs 2-DOF PC vs UC-CMC vs Exact Oracle)
  clip7_k8_lowfps.mp4        : Stride k=8 low-FPS SOF RANSAC failure -> Identity vs UC-CMC fallback + radial gate
  clip8_noise_leverarm.mp4   : 2-deg rotation noise: Noisy SOF vs Matched Constant Gate (+24.35 px) vs UC-CMC Lever-Arm
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.environ.get("VT_SRC", str(Path(__file__).resolve().parent.parent / "src")))
import bench_canvas_oracle as bco
import bench_data
import bench_prep as P
import uccmc
from bench_reid import emb_path, load_embs
from bench_track import run_tracking, uc_arm, uc_frame_stats
from bench_warp_variants import to_sim

OUT = Path("/tmp/vt_video_clips")
OUT.mkdir(parents=True, exist_ok=True)

FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_R = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
F_H1 = ImageFont.truetype(FONT_B, 28)
F_H2 = ImageFont.truetype(FONT_R, 19)
F_PT = ImageFont.truetype(FONT_B, 20)
F_PS = ImageFont.truetype(FONT_R, 17)
F_SM = ImageFont.truetype(FONT_B, 16)

# BGR track palette
PALETTE = [
    (240, 180, 45), (185, 210, 40), (75, 195, 250), (245, 135, 155),
    (135, 215, 90), (225, 145, 75), (190, 130, 245), (90, 225, 235),
]


def put_pil_texts(canvas_bgr: np.ndarray, items: list[tuple]) -> np.ndarray:
    """items: (x, y, text, font, rgb_tuple)"""
    im = Image.fromarray(cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(im)
    for x, y, txt, fnt, col in items:
        dr.text((x, y), txt, font=fnt, fill=col)
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def load_mot_txt(path: Path) -> np.ndarray:
    if not path.exists() or path.stat().st_size == 0:
        return np.zeros((0, 7), np.float64)
    a = np.loadtxt(str(path), delimiter=",", ndmin=2)
    t = a[:, 0] - 1.0
    tid = a[:, 1]
    x1, y1 = a[:, 2], a[:, 3]
    x2, y2 = a[:, 2] + a[:, 4], a[:, 3] + a[:, 5]
    cls = a[:, 7] if a.shape[1] > 7 else np.zeros(len(a))
    return np.stack([t, tid, x1, y1, x2, y2, cls], 1)


def iou_xyxy(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    ua = np.maximum((a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]), 1e-6)
    ub = np.maximum((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]), 1e-6)
    return inter / (ua[:, None] + ub[None, :] - inter + 1e-6)


def cumulative_switches(gt: np.ndarray, pred: np.ndarray, T: int):
    last_pid = {}
    sw_per_t = np.zeros(T, dtype=int)
    switched_pids = {}
    for t in range(T):
        g = gt[gt[:, 0] == t]
        p = pred[pred[:, 0] == t]
        sw_t = set()
        if len(g) and len(p):
            m = iou_xyxy(g[:, 2:6], p[:, 2:6])
            if np.any(g[:, 6] > 0):
                m[g[:, 6][:, None] != p[:, 6][None, :]] = 0.0
            ur, uc = set(), set()
            rs, cs = np.where(m >= 0.5)
            for idx in np.argsort(-m[rs, cs]):
                i, j = int(rs[idx]), int(cs[idx])
                if i not in ur and j not in uc:
                    ur.add(i); uc.add(j)
                    gid, pid = int(g[i, 1]), int(p[j, 1])
                    if gid in last_pid and last_pid[gid] != pid:
                        sw_per_t[t] += 1
                        sw_t.add(pid)
                    last_pid[gid] = pid
        switched_pids[t] = sw_t
    return np.cumsum(sw_per_t), switched_pids


def draw_tracks(img: np.ndarray, pred: np.ndarray, t: int, sw_set: set,
                trail: int = 10, gate_fn=None, pbar_xy=None) -> np.ndarray:
    vis = img.copy()
    H, W = vis.shape[:2]
    lw = max(2, W // 620)
    p_now = pred[pred[:, 0] == t]
    p_hist = pred[(pred[:, 0] >= max(0, t - trail)) & (pred[:, 0] <= t)]
    if pbar_xy is not None and np.all(np.isfinite(pbar_xy)):
        px, py = int(round(pbar_xy[0])), int(round(pbar_xy[1]))
        cv2.drawMarker(vis, (px, py), (210, 235, 50), cv2.MARKER_CROSS, max(18, W // 55), lw, cv2.LINE_AA)
    for row in p_now:
        pid = int(row[1])
        x1, y1, x2, y2 = [int(round(v)) for v in row[2:6]]
        is_sw = pid in sw_set
        col = (55, 65, 240) if is_sw else PALETTE[pid % len(PALETTE)]
        if gate_fn is not None:
            gpx = int(round(gate_fn(0.5 * (x1 + x2), 0.5 * (y1 + y2))))
            if gpx > 1:
                cv2.rectangle(vis, (x1 - gpx, y1 - gpx), (x2 + gpx, y2 + gpx), (190, 220, 45), max(1, lw - 1), cv2.LINE_AA)
        sub = p_hist[p_hist[:, 1] == pid]
        if len(sub) >= 2:
            sub = sub[np.argsort(sub[:, 0])]
            pts = np.stack([(sub[:, 2] + sub[:, 4]) * 0.5, (sub[:, 3] + sub[:, 5]) * 0.5], 1).astype(np.int32)
            cv2.polylines(vis, [pts], False, col, lw, cv2.LINE_AA)
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, lw + (2 if is_sw else 0), cv2.LINE_AA)
        lbl = f"SW#{pid%1000}" if is_sw else f"#{pid%1000}"
        fs = 0.54 * max(1.0, W / 1080.0)
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, fs, max(1, lw))
        ty = max(th + 5, y1 - 2)
        pill_bg = (50, 56, 202) if is_sw else (78, 52, 32)
        cv2.rectangle(vis, (x1, ty - th - 5), (x1 + tw + 8, ty + 2), pill_bg, -1)
        cv2.putText(vis, lbl, (x1 + 4, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, fs,
                    (180, 248, 255) if is_sw else (250, 252, 254), max(1, lw), cv2.LINE_AA)
    return vis


def fit_tile(img: np.ndarray, tw: int, th: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = max(tw / w, th / h)
    nw, nh = max(tw, int(round(w * s))), max(th, int(round(h * s)))
    rs = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    y0 = max(0, (nh - th) // 2)
    x0 = max(0, (nw - tw) // 2)
    return rs[y0:y0 + th, x0:x0 + tw].copy()


def compute_smooth_roi_centers(gt: np.ndarray, T: int, W: int, H: int, alpha: float = 0.18) -> np.ndarray:
    """Compute smooth per-frame ROI focus centers (T, 2) tracking the densest target cluster."""
    raw_c = np.zeros((T, 2), np.float64)
    last = np.array([W * 0.5, H * 0.55], np.float64)
    for t in range(T):
        g = gt[gt[:, 0] == t]
        if len(g) >= 2:
            cx = 0.5 * (g[:, 2] + g[:, 4])
            cy = 0.5 * (g[:, 3] + g[:, 5])
            pts = np.stack([cx, cy], 1)
            d2 = np.sum((pts[:, None, :] - pts[None, :, :]) ** 2, -1)
            nbrs = np.sum(d2 < (min(W, H) * 0.22) ** 2, axis=1)
            hub = pts[int(np.argmax(nbrs))]
            near = pts[np.sum((pts - hub) ** 2, 1) < (min(W, H) * 0.22) ** 2]
            last = np.median(near, axis=0)
        elif len(g) == 1:
            last = np.array([0.5 * (g[0, 2] + g[0, 4]), 0.5 * (g[0, 3] + g[0, 5])])
        raw_c[t] = last
    sm = np.zeros_like(raw_c)
    sm[0] = raw_c[0]
    for t in range(1, T):
        sm[t] = (1.0 - alpha) * sm[t - 1] + alpha * raw_c[t]
    return sm


def dual_tier_tile(vis: np.ndarray, center_xy: np.ndarray, pw: int = 616,
                   top_h: int = 342, bar_h: int = 24, bot_h: int = 334, zoom: float = 2.35) -> np.ndarray:
    """Stack full-frame view (with ROI box) on top and 2.35x ROI close-up on bottom (total height 700, zero bars)."""
    H, W = vis.shape[:2]
    cw = min(W, max(220, int(round(W / zoom))))
    ch = min(H, max(120, int(round(cw * bot_h / pw))))
    cw = min(W, int(round(ch * pw / bot_h)))
    cx, cy = float(center_xy[0]), float(center_xy[1])
    x1 = int(np.clip(round(cx - cw * 0.5), 0, max(0, W - cw)))
    y1 = int(np.clip(round(cy - ch * 0.5), 0, max(0, H - ch)))
    x2, y2 = min(W, x1 + cw), min(H, y1 + ch)

    top_src = vis.copy()
    cv2.rectangle(top_src, (x1, y1), (x2, y2), (40, 225, 255), max(2, W // 520), cv2.LINE_AA)
    top_im = fit_tile(top_src, pw, top_h)
    crop = vis[y1:y2, x1:x2]
    bot_im = cv2.resize(crop, (pw, bot_h), interpolation=cv2.INTER_LINEAR)

    bar = np.full((bar_h, pw, 3), (247, 234, 220), dtype=np.uint8)  # light ice #DCEAF7
    cv2.line(bar, (0, 0), (pw, 0), (226, 204, 180), 1)
    cv2.line(bar, (0, bar_h - 1), (pw, bar_h - 1), (226, 204, 180), 1)
    cv2.putText(bar, f"SYNCHRONIZED {zoom:.1f}x TARGET-CLUSTER CLOSE-UP (YELLOW ROI)",
                (10, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.49, (73, 43, 22), 1, cv2.LINE_AA)
    return np.vstack([top_im, bar, bot_im])


def encode_mp4(frames_iter, out_path: Path, in_fps: int = 20):
    cmd = [
        "/usr/bin/ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", "1920x1080", "-r", str(in_fps), "-i", "-",
        "-r", "30", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-crf", "19", "-preset", "fast", str(out_path),
    ]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    n = 0
    for f in frames_iter:
        p.stdin.write(f.tobytes())
        n += 1
    p.stdin.close()
    err = p.stderr.read().decode("utf-8", errors="replace")
    p.wait()
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg failed on {out_path}: {err[-600:]}")
    print(f"WROTE {out_path.name} ({n} frames @ {in_fps}->30fps)", flush=True)


def draw_header(canvas: np.ndarray, tag: str, title: str, subtitle: str) -> np.ndarray:
    cv2.rectangle(canvas, (0, 0), (1920, 82), (250, 242, 234), -1)  # light ice #EAF2FA
    cv2.rectangle(canvas, (0, 82), (1920, 86), (147, 93, 43), -1)   # muted steel-blue #2B5D93
    canvas = put_pil_texts(canvas, [
        (26, 6, tag, F_SM, (43, 93, 147)),
        (26, 25, title, F_H1, (22, 43, 73)),
        (26, 57, subtitle, F_H2, (58, 82, 108)),
    ])
    return canvas


def draw_dose_waveform(canvas: np.ndarray, dose: np.ndarray, t: int, t0: int, t1: int,
                       y0: int, h: int, label: str, extra_note: str = "") -> np.ndarray:
    W = canvas.shape[1]
    cv2.rectangle(canvas, (20, y0), (W - 20, y0 + h), (251, 246, 241), -1)  # #F1F6FB
    cv2.rectangle(canvas, (20, y0), (W - 20, y0 + h), (232, 217, 201), 2)   # #C9D9E8
    seg = np.nan_to_num(dose[t0:t1], nan=0.0)
    if len(seg) < 2:
        return canvas
    dmax = max(float(np.max(seg)) * 1.15, 5.0)
    px0, px1 = 64, W - 44
    py0, py1 = y0 + 38, y0 + h - 14
    ym = (py0 + py1) // 2
    cv2.line(canvas, (px0, ym), (px1, ym), (235, 224, 212), 1)
    xs = np.linspace(px0, px1, len(seg)).astype(np.int32)
    ys = (py1 - (np.clip(seg, 0, dmax) / dmax) * (py1 - py0)).astype(np.int32)
    poly = np.vstack([[px0, py1], np.stack([xs, ys], 1), [px1, py1]]).astype(np.int32)
    overlay = canvas.copy()
    cv2.fillPoly(overlay, [poly], (247, 231, 215))  # #D7E7F7
    cv2.addWeighted(overlay, 0.52, canvas, 0.48, 0, canvas)
    cv2.polylines(canvas, [np.stack([xs, ys], 1)], False, (147, 93, 43), 2, cv2.LINE_AA)
    ci = int(np.clip(t - t0, 0, len(seg) - 1))
    cx, cy = int(xs[ci]), int(ys[ci])
    cv2.line(canvas, (cx, py0 - 4), (cx, py1 + 2), (65, 70, 205), 2)
    cv2.circle(canvas, (cx, cy), 6, (65, 70, 205), -1, cv2.LINE_AA)
    info = f"{label}   |   Frame {t+1}   |   Current = {seg[ci]:.1f} px/step (window peak {np.max(seg):.1f} px)"
    if extra_note:
        info += f"   |   {extra_note}"
    im_tmp = Image.new("RGB", (1, 1))
    dr_tmp = ImageDraw.Draw(im_tmp)
    f_use = F_PS
    if dr_tmp.textlength(info, font=f_use) > (W - 80):
        f_use = ImageFont.truetype(FONT_R, 15)
    return put_pil_texts(canvas, [(36, y0 + 9, info, f_use, (22, 43, 73))])


def render_3panel_scenes(scenes: list[dict], out_name: str, in_fps: int = 15):
    """Each scene dict: tag, title, subtitle, seq, dose, t0, t1, arms, trail, note.
    arms: list of (panel_title, style_tuple, pred, metric_str, gate_fn_for_t, pbar_fn_for_t)
    """
    def gen():
        pw, ph = 616, 700
        for sc in scenes:
            seq = sc["seq"]
            t0, t1 = sc["t0"], min(sc["t1"], seq.T)
            arms = sc["arms"]
            cums, sws = [], []
            for arm in arms:
                c, s = cumulative_switches(seq.gt, arm[2], seq.T)
                cums.append(c); sws.append(s)
            roi_centers = compute_smooth_roi_centers(seq.gt, seq.T, seq.W, seq.H)
            for t in range(t0, t1):
                raw = cv2.imread(seq.frames[t])
                canvas = np.full((1080, 1920, 3), 252, dtype=np.uint8)
                canvas[:, :, 0] = 254; canvas[:, :, 1] = 252; canvas[:, :, 2] = 250  # #FAFCFE
                canvas = draw_header(canvas, sc["tag"], sc["title"], sc["subtitle"])
                texts = []
                for k, arm in enumerate(arms):
                    ptitle, st_tup, pr, mstr = arm[:4]
                    bfill, bborder, bstripe, sub_rgb = st_tup
                    gfn = arm[4](t) if len(arm) > 4 and arm[4] is not None else None
                    pbar = arm[5](t) if len(arm) > 5 and arm[5] is not None else None
                    x0 = 20 + k * 632
                    vis = draw_tracks(raw, pr, t, sws[k][t], trail=sc.get("trail", 9),
                                      gate_fn=gfn, pbar_xy=pbar)
                    tile = dual_tier_tile(vis, roi_centers[t], pw=pw)
                    canvas[152:152 + ph, x0:x0 + pw] = tile
                    cv2.rectangle(canvas, (x0, 92), (x0 + pw, 152), bfill, -1)
                    cv2.rectangle(canvas, (x0, 92), (x0 + 6, 152), bstripe, -1)
                    cv2.rectangle(canvas, (x0, 92), (x0 + pw, 152 + ph), bborder, 2)
                    cv2.line(canvas, (x0, 152), (x0 + pw, 152), bborder, 1)
                    texts.append((x0 + 16, 97, ptitle, F_PT, (22, 43, 73)))
                    texts.append((x0 + 16, 124, f"{mstr}  |  Live Cum. IDSW: {int(cums[k][t])}", F_PS, sub_rgb))
                canvas = put_pil_texts(canvas, texts)
                canvas = draw_dose_waveform(canvas, sc["dose"], t, t0, t1, 866, 196,
                                            sc.get("dose_label", f"Pose-free ego-motion dose d_t ({seq.name})"),
                                            sc.get("note", ""))
                yield canvas
    encode_mp4(gen(), OUT / out_name, in_fps=in_fps)


def render_4panel_scenes(scenes: list[dict], out_name: str, in_fps: int = 15):
    """2x2 grid dynamic scenes. Each arm: (ptitle, style_tuple, pr, mstr)"""
    def gen():
        pw, ph = 930, 420
        for sc in scenes:
            seq = sc["seq"]
            t0, t1 = sc["t0"], min(sc["t1"], seq.T)
            arms = sc["arms"]
            cums, sws = [], []
            for arm in arms:
                c, s = cumulative_switches(seq.gt, arm[2], seq.T)
                cums.append(c); sws.append(s)
            for t in range(t0, t1):
                raw_default = None if sc.get("vframes") is not None else cv2.imread(seq.frames[t])
                canvas = np.full((1080, 1920, 3), 252, dtype=np.uint8)
                canvas[:, :, 0] = 254; canvas[:, :, 1] = 252; canvas[:, :, 2] = 250
                sub = sc["subtitle"](t) if callable(sc["subtitle"]) else sc["subtitle"]
                canvas = draw_header(canvas, sc["tag"], sc["title"], sub)
                texts = []
                for k, arm in enumerate(arms):
                    ptitle, st_tup, pr, mstr = arm[:4]
                    bfill, bborder, bstripe, sub_rgb = st_tup
                    base_im = sc["vframes"][t] if sc.get("vframes") is not None else raw_default
                    gx = 20 + (k % 2) * 950
                    gy = 92 + (k // 2) * 484
                    vis = draw_tracks(base_im, pr, t, sws[k][t], trail=sc.get("trail", 8))
                    tile = fit_tile(vis, pw, ph)
                    canvas[gy + 52:gy + 52 + ph, gx:gx + pw] = tile
                    cv2.rectangle(canvas, (gx, gy), (gx + pw, gy + 52), bfill, -1)
                    cv2.rectangle(canvas, (gx, gy), (gx + 6, gy + 52), bstripe, -1)
                    cv2.rectangle(canvas, (gx, gy), (gx + pw, gy + 52 + ph), bborder, 2)
                    cv2.line(canvas, (gx, gy + 52), (gx + pw, gy + 52), bborder, 1)
                    texts.append((gx + 16, gy + 4, ptitle, F_PT, (22, 43, 73)))
                    texts.append((gx + 16, gy + 28, f"{mstr}  |  Live Cum. IDSW: {int(cums[k][t])}", F_PS, sub_rgb))
                canvas = put_pil_texts(canvas, texts)
                yield canvas
    encode_mp4(gen(), OUT / out_name, in_fps=in_fps)


def main():
    only = {s.strip() for s in os.environ.get("ONLY_CLIPS", "").split(",") if s.strip()}
    def want(k):
        return (not only) or (k in only)
    cv2.setNumThreads(2)
    vd = {s.name: s for s in bench_data.load("visdrone", "test-dev")}
    vd_s8 = {s.name: s for s in bench_data.load("visdrone", "test-dev_s8")}
    ua = {s.name: s for s in bench_data.load("uavdt", "test")}

    run_uc = Path("/data/work/bench_runs/visdrone_td_v11l_uc")
    run_ext = Path("/data/work/bench_runs/visdrone_td_v11l_extsota")
    run_s8 = Path("/data/work/bench_runs/visdrone_test-dev_s8_v11l_uc")
    cache_k1 = Path("/data/work/bench_cache/visdrone_test-dev")
    cache_k8 = Path("/data/work/bench_cache/visdrone_test-dev_s8")

    # Light pastel panel header styles: (fill_bgr, border_bgr, stripe_bgr, sub_rgb)
    C_RED = ((236, 236, 253), (195, 195, 235), (65, 70, 205), (145, 35, 35))
    C_AMB = ((232, 246, 254), (170, 212, 238), (32, 130, 210), (138, 68, 12))
    C_BLU = ((252, 243, 234), (240, 214, 188), (176, 108, 43), (30, 68, 118))
    C_TEL = ((242, 246, 230), (210, 222, 174), (120, 138, 15), (15, 104, 88))
    C_NVY = ((249, 245, 241), (225, 213, 203), (125, 105, 88), (58, 74, 96))

    def load_dose(sname, cdir=cache_k1):
        d = np.load(cdir / "dose" / f"{sname}.npz")
        return np.nan_to_num(np.hypot(d["vx"], d["vy"]), nan=0.0)

    # 1. Clip 1: Full-rate rapid camera turns (2 sequences: uav0000009_03358_v + uav0000297_00000_v)
    s09, s297 = vd["uav0000009_03358_v"], vd["uav0000297_00000_v"]
    if want("1"):
        render_3panel_scenes([
            dict(
                tag="DYNAMIC SEQUENCE 1A  |  FULL-RATE RAPID UAV TURN (VISDRONE2019-MOT TEST-DEV)",
                title="Uncompensated Priors Shift Onto Neighboring Vehicles vs. Virtual Tripod",
                subtitle="Sequence uav0000009_03358_v (shared YOLO11l 1280 px)  |  ByteTrack HOTA: 39.8% -> 56.2% (+16.4 pts), IDSW: 264 -> 41 (-84%)",
                seq=s09, dose=load_dose(s09.name), t0=65, t1=195, trail=10,
                note="Red SW# tags mark live identity switches",
                arms=[
                    ("ByteTrack: No CMC", C_RED, load_mot_txt(run_uc / "bytetrack__off" / f"{s09.name}.txt"), "Seq HOTA 39.8% (264 IDSW)"),
                    ("ByteTrack: SOF (Exact Similarity)", C_BLU, load_mot_txt(run_uc / "bytetrack__sof" / f"{s09.name}.txt"), "Seq HOTA 56.1% (42 IDSW)"),
                    ("ByteTrack: UC-CMC (Ours, frozen)", C_TEL, load_mot_txt(run_uc / "bytetrack__uc_fcb_k2" / f"{s09.name}.txt"), "Seq HOTA 56.2% (41 IDSW)"),
                ],
            ),
            dict(
                tag="DYNAMIC SEQUENCE 1B  |  HIGH-TRANSIENT URBAN INTERSECTION MANEUVER",
                title="Peak 27.5 px/frame Camera Sweep Preserved Without Identity Fracture",
                subtitle="Sequence uav0000297_00000_v (shared YOLO11l 1280 px)  |  ByteTrack HOTA: 45.9% -> 54.2% (+8.3 pts), IDSW: 106 -> 16 (-85%)",
                seq=s297, dose=load_dose(s297.name), t0=45, t1=160, trail=10,
                note="All 9 compensable trackers improve significantly (Holm p <= 0.003)",
                arms=[
                    ("ByteTrack: No CMC", C_RED, load_mot_txt(run_uc / "bytetrack__off" / f"{s297.name}.txt"), "Seq HOTA 45.9% (106 IDSW)"),
                    ("ByteTrack: SOF (Exact Similarity)", C_BLU, load_mot_txt(run_uc / "bytetrack__sof" / f"{s297.name}.txt"), "Seq HOTA 54.1% (16 IDSW)"),
                    ("ByteTrack: UC-CMC (Ours, frozen)", C_TEL, load_mot_txt(run_uc / "bytetrack__uc_fcb_k2" / f"{s297.name}.txt"), "Seq HOTA 54.2% (16 IDSW)"),
                ],
            ),
        ], "clip1_k1_turn.mp4", in_fps=15)

    # 2. Clip 2: 2x2 Multi-tracker generalization (BoT-SORT & CVPR'25 TrackTrack across 2 sequences)
    s249b, s249a = vd["uav0000249_02688_v"], vd["uav0000249_00001_v"]
    if want("2"):
        render_4panel_scenes([
            dict(
                tag="DYNAMIC SEQUENCE 2A  |  CROSS-ARCHITECTURE PAIRED COMPARISON (MOTION + APPEARANCE)",
                title="BoT-SORT and CVPR 2025 TrackTrack Under Identical Detections & OSNet Embeddings",
                subtitle="Sequence uav0000249_02688_v: BoT-SORT +15.2 HOTA (69 -> 6 IDSW)  |  TrackTrack+R +8.4 HOTA (69 -> 8 IDSW)",
                seq=s249b, t0=30, t1=160, trail=9,
                arms=[
                    ("BoT-SORT: No CMC", C_RED, load_mot_txt(run_uc / "botsort__off" / f"{s249b.name}.txt"), "Seq HOTA 39.2% (69 IDSW)"),
                    ("BoT-SORT: + UC-CMC (Ours)", C_TEL, load_mot_txt(run_uc / "botsort__uc_fcb_k2" / f"{s249b.name}.txt"), "Seq HOTA 54.4% (+15.2, 6 IDSW)"),
                    ("TrackTrack+R (CVPR'25): No CMC", C_RED, load_mot_txt(run_ext / "tracktrack__off" / f"{s249b.name}.txt"), "Seq HOTA 46.8% (69 IDSW)"),
                    ("TrackTrack+R (CVPR'25): + UC-CMC", C_BLU, load_mot_txt(run_ext / "tracktrack__uc_fcb_k2" / f"{s249b.name}.txt"), "Seq HOTA 55.2% (+8.4, 8 IDSW)"),
                ],
            ),
            dict(
                tag="DYNAMIC SEQUENCE 2B  |  URBAN ARTERIAL FLIGHT ACROSS TRACKER PARADIGMS",
                title="Consistent Identity Preservation Across Pure-Motion and Track-Centric Matchers",
                subtitle="Sequence uav0000249_00001_v: ByteTrack 87 -> 2 IDSW (+8.3 HOTA)  |  TrackTrack+R 55 -> 2 IDSW (+6.9 HOTA)",
                seq=s249a, t0=45, t1=165, trail=9,
                arms=[
                    ("ByteTrack: No CMC", C_RED, load_mot_txt(run_uc / "bytetrack__off" / f"{s249a.name}.txt"), "Seq HOTA 50.6% (87 IDSW)"),
                    ("ByteTrack: + UC-CMC (Ours)", C_TEL, load_mot_txt(run_uc / "bytetrack__uc_fcb_k2" / f"{s249a.name}.txt"), "Seq HOTA 58.8% (+8.3, 2 IDSW)"),
                    ("TrackTrack+R (CVPR'25): No CMC", C_RED, load_mot_txt(run_ext / "tracktrack__off" / f"{s249a.name}.txt"), "Seq HOTA 53.6% (55 IDSW)"),
                    ("TrackTrack+R (CVPR'25): + UC-CMC", C_BLU, load_mot_txt(run_ext / "tracktrack__uc_fcb_k2" / f"{s249a.name}.txt"), "Seq HOTA 60.5% (+6.9, 2 IDSW)"),
                ],
            ),
        ], "clip2_multitracker.mp4", in_fps=15)

    # 3. Clip 3: Zero-leakage val-calibrated operating point on dense small aerial targets
    if want("3"):
        s88, s77 = vd["uav0000088_00290_v"], vd["uav0000077_00720_v"]
        sc_valcal = []
        for sq, a0, a1, tag_id in [(s88, 30, 145, "3A"), (s77, 40, 155, "3B")]:
            dets_reg = P.load_dets(cache_k1 / "det" / "v11l_reg1280" / f"{sq.name}.npz")
            embs_reg = load_embs(emb_path("visdrone", "test-dev", "v11l_reg1280", "osnet025", sq.name), dets_reg)
            w_ucf_reg = np.load(cache_k1 / "cmc" / "v11l_reg1280" / "uc_f" / f"{sq.name}.npy")
            fst_reg = uc_frame_stats("visdrone", "test-dev", "v11l_reg1280", sq, uc_arm("uc_fcb"))
            cfg_bot = {"track_high_thresh": 0.40, "new_track_thresh": 0.45, "det_thresh": 0.25}
            p_def_off = load_mot_txt(run_uc / "botsort__off" / f"{sq.name}.txt")
            p_cal_off = run_tracking("botsort", "off", sq, dets_reg, None, cfg_bot, False, embs=embs_reg)
            p_cal_uc = run_tracking("botsort", "uc_fcb", sq, dets_reg, w_ucf_reg, cfg_bot, False, embs=embs_reg, fstats=fst_reg)
            sc_valcal.append(dict(
                tag=f"DYNAMIC SEQUENCE {tag_id}  |  ZERO-LEAKAGE VAL-CALIBRATED OPERATING POINT (TABLE 6)",
                title="Recovering Low-Score Small Aerial Targets + Frozen UC-CMC (Up to 51.4 HOTA Split SOTA)",
                subtitle=f"Sequence {sq.name}: Default MOT17 Threshold (0.60, Off) vs. Val-Calibrated (tau=0.40, Off) vs. Val-Calibrated + UC-CMC",
                seq=sq, dose=load_dose(sq.name), t0=a0, t1=a1, trail=9,
                note="Calibrated UC-CMC: BoT-SORT+R 51.0 HOTA / TrackTrack+R 51.4 HOTA",
                arms=[
                    ("Default Off (MOT17 tau=0.60)", C_RED, p_def_off, "Misses small targets + swaps"),
                    ("Val-Calibrated Off (tau=0.40)", C_AMB, p_cal_off, "Higher recall, uncompensated"),
                    ("Val-Calibrated + UC-CMC (Ours)", C_TEL, p_cal_uc, "Split SOTA: 51.0-51.4 HOTA"),
                ],
            ))
        render_3panel_scenes(sc_valcal, "clip3_valcal_dense.mp4", in_fps=15)

    # 4. Clip 4: Cross-benchmark VisDrone vs UAVDT-M (calm highway M0203 vs high-rel-dose M0602 & M0601)
    if want("4"):
        s_vd4 = vd["uav0000120_04775_v"]
        s_u_calm = ua["M0203"]
        s_u_high = ua["M0602"]
        u1_t0, u2_t0, vd_t0, n_c4 = 40, 255, 30, 135
        im_u1 = [cv2.imread(p) for p in s_u_calm.frames[u1_t0:u1_t0 + n_c4]]
        im_u2 = [cv2.imread(p) for p in s_u_high.frames[u2_t0:u2_t0 + n_c4]]
        vx1, vy1, _ = P.phase_dose(im_u1, s_u_calm.W, s_u_calm.H)
        vx2, vy2, _ = P.phase_dose(im_u2, s_u_high.W, s_u_high.H)
        du1 = np.nan_to_num(np.hypot(vx1, vy1), nan=0.0)
        du2 = np.nan_to_num(np.hypot(vx2, vy2), nan=0.0)
        dvd4 = load_dose(s_vd4.name)
        rc_vd4 = compute_smooth_roi_centers(s_vd4.gt, s_vd4.T, s_vd4.W, s_vd4.H)
        rc_u1 = compute_smooth_roi_centers(s_u_calm.gt, s_u_calm.T, s_u_calm.W, s_u_calm.H)
        rc_u2 = compute_smooth_roi_centers(s_u_high.gt, s_u_high.T, s_u_high.W, s_u_high.H)

        def gen_clip4():
            pw, ph = 616, 700
            for k in range(n_c4):
                canvas = np.full((1080, 1920, 3), 252, dtype=np.uint8)
                canvas[:, :, 0] = 254; canvas[:, :, 1] = 252; canvas[:, :, 2] = 250
                canvas = draw_header(
                    canvas,
                    "DYNAMIC SEQUENCE 4  |  CROSS-BENCHMARK RELATIVE-DOSE EXPOSURE CONTRAST (VISDRONE VS. UAVDT-M)",
                    "Why VisDrone Gains +2.2..+4.7 HOTA While UAVDT Is Equivalent to Zero: 9x Exposure Gap",
                    "High relative dose (d_t / object_scale >= 0.1): 20.4% of VisDrone boxes vs. only 2.3% of UAVDT-M boxes",
                )
                panels = [
                    (cv2.imread(s_vd4.frames[vd_t0 + k]), s_vd4.gt[s_vd4.gt[:, 0] == vd_t0 + k], dvd4[vd_t0 + k],
                     rc_vd4[vd_t0 + k], "VisDrone uav0000120_04775_v", "Agile urban flight (20.4% >=0.1)", C_RED),
                    (im_u1[k].copy(), s_u_calm.gt[s_u_calm.gt[:, 0] == u1_t0 + k], du1[k],
                     rc_u1[u1_t0 + k], "UAVDT-M M0203 (Typical Clip)", "Smooth camera: TOST equiv. to 0", C_NVY),
                    (im_u2[k].copy(), s_u_high.gt[s_u_high.gt[:, 0] == u2_t0 + k], du2[k],
                     rc_u2[u2_t0 + k], "UAVDT-M M0602 (f256-390 Jerk)", "12 px targets + 19.2 px/f jerk (+5.0 HOTA)", C_TEL),
                ]
                texts = []
                for idx_p, (im, gt_rows, dval, rcen, h1, h2, bc) in enumerate(panels):
                    bfill, bborder, bstripe, sub_rgb = bc
                    x0 = 20 + idx_p * 632
                    scales = []
                    for r in gt_rows:
                        gid = int(r[1])
                        col = PALETTE[gid % len(PALETTE)]
                        x1, y1, x2, y2 = [int(round(v)) for v in r[2:6]]
                        cv2.rectangle(im, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)
                        scales.append(math.sqrt(max(1.0, (x2 - x1) * (y2 - y1))))
                    med_s = float(np.median(scales)) if scales else 16.0
                    rel_d = dval / max(med_s, 1.0)
                    canvas[152:152 + ph, x0:x0 + pw] = dual_tier_tile(im, rcen, pw=pw)
                    cv2.rectangle(canvas, (x0, 92), (x0 + pw, 152), bfill, -1)
                    cv2.rectangle(canvas, (x0, 92), (x0 + 6, 152), bstripe, -1)
                    cv2.rectangle(canvas, (x0, 92), (x0 + pw, 152 + ph), bborder, 2)
                    cv2.line(canvas, (x0, 152), (x0 + pw, 152), bborder, 1)
                    texts.append((x0 + 16, 97, h1, F_PT, (22, 43, 73)))
                    texts.append((x0 + 16, 124, f"{h2} | rel={rel_d:.2f}", F_PS, sub_rgb))
                canvas = put_pil_texts(canvas, texts)
                canvas = draw_dose_waveform(canvas, du2, k, 0, n_c4, 866, 196,
                                            "UAVDT M0602 dose d_t (19.2 px/f jerk @ f336)",
                                            "Pooled regression: +5.32 HOTA / 10% rel-dose >= 0.25")
                yield canvas
        encode_mp4(gen_clip4(), OUT / "clip4_cross_benchmark.mp4", in_fps=12)

    # 5. Clip 5: State-update coupling (Hybrid-SORT: Off vs 4-Corner Generic AABB Collapse vs Exact Similarity)
    if want("5"):
        sc_path = []
        for sq, a0, a1, tid in [(s09, 75, 190, "5A"), (s249b, 35, 145, "5B")]:
            dets_11 = P.load_dets(cache_k1 / "det" / "v11l_1280" / f"{sq.name}.npz")
            w_sim = np.load(cache_k1 / "cmc" / "v11l_1280" / "sof" / f"{sq.name}.npy")
            w_gen = w_sim.copy()
            w_gen[:, 0, 0] *= (1.0 + 1e-6)  # triggers BoxMOT generic 4-corner AABB Jacobian without altering geometry
            p_hoff = load_mot_txt(run_uc / "hybridsort__off" / f"{sq.name}.txt")
            p_hsim = load_mot_txt(run_uc / "hybridsort__sof" / f"{sq.name}.txt")
            p_hgen = run_tracking("hybridsort", "sof", sq, dets_11, w_gen, {}, False)
            sc_path.append(dict(
                tag=f"DYNAMIC SEQUENCE {tid}  |  BOUNDING-BOX STATE-UPDATE COUPLING [EQ. (10) & TABLE 16]",
                title="How a Warp Enters the Kalman Box State Matters More Than the Estimator",
                subtitle=f"Hybrid-SORT on {sq.name}: 1e-6 non-similarity perturbation triggers 4-corner AABB covariance inflation (-22.9 HOTA on split)",
                seq=sq, dose=load_dose(sq.name), t0=a0, t1=a1, trail=8,
                note="Frobenius exact-similarity proj. [Eq. (11)] restores 46.4% VD & 48.5% UA HOTA",
                arms=[
                    ("Hybrid-SORT: No CMC", C_AMB, p_hoff, "Split HOTA 43.6%"),
                    ("Generic 4-Corner AABB Path", C_RED, p_hgen, "Split HOTA 23.5% (-22.9 collapse!)"),
                    ("Frobenius Exact-Similarity Path", C_TEL, p_hsim, "Split HOTA 46.4% (+2.8 gain)"),
                ],
            ))
        render_3panel_scenes(sc_path, "clip5_state_coupling.mp4", in_fps=15)

    # 6. Clip 6: Virtual-camera causal injection L4_extreme (2x2 across 2 clips: uav0000073_04464_v & uav0000161_00000_v)
    if want("6"):
        cal1280 = json.loads((cache_k1.parent / "uccmc_calib_visdrone_v11l_1280.json").read_text())
        sc_vcam = []
        for cname, tid in [("uav0000073_04464_v", "6A"), ("uav0000161_00000_v", "6B")]:
            s_idx = bco.CALM_SEQS.index(cname)
            sq = vd[cname]
            T = min(sq.T, 100)
            Wv, Hv, Ms = bco.virtual_camera_matrices(T, sq.W, sq.H, bco.LEVELS["L4_extreme"], seed=s_idx + 1)
            vframes = [cv2.warpAffine(cv2.imread(sq.frames[t]), Ms[t, :2, :3], (Wv, Hv),
                                      flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101) for t in range(T)]
            vseq = bco.transform_seq_annotations(sq, Ms, Wv, Hv, T)
            dets_v = P.load_dets(Path(f"/tmp/canvas_oracle_dets/{cname}__L4_extreme.npz"))
            dets_v = [d[(d[:, 2] > d[:, 0]) & (d[:, 3] > d[:, 1])] if len(d) else d for d in dets_v]
            orig_sof = np.load(cache_k1 / "cmc" / "v11l_1280" / "sof" / f"{cname}.npy")[:T].astype(np.float64)
            vx, vy, _ = P.phase_dose(vframes, Wv, Hv)
            w_pc = P.warps_pc(vx, vy)
            masks = [d[d[:, 4] >= P.MASK_CONF, :4].astype(np.float64) for d in dets_v]
            w_sof_raw, stats_c = uccmc.record_sof_stats(vframes, masks)
            w_sof = to_sim(w_sof_raw)
            w_ucf, bad_c = uccmc.fallback_warps(w_sof, w_pc, stats_c[:, 0])
            fstats_c = uccmc.frame_stats(stats_c, bad_c, Wv, Hv,
                                         cal1280["fallback_var_work2"] * (Wv / 256.0) ** 2, cal1280["fallback_rot2_rad2"])
            w_orc = to_sim(np.stack([np.eye(3)] + [Ms[t] @ orig_sof[t] @ np.linalg.inv(Ms[t - 1]) for t in range(1, T)]))
            p_off = run_tracking("bytetrack", "off", vseq, dets_v, None, {}, False)
            p_pc = run_tracking("bytetrack", "sof", vseq, dets_v, w_pc, {}, False)
            p_uc = run_tracking("bytetrack", "uc_fcb", vseq, dets_v, w_ucf, {}, False, fstats=fstats_c)
            p_orc = run_tracking("bytetrack", "sof", vseq, dets_v, w_orc, {}, False)
            sc_vcam.append(dict(
                tag=f"DYNAMIC SEQUENCE {tid}  |  PURE VIRTUAL-CAMERA CAUSAL INJECTION L4 (0.72x IN-BOUNDS VIEWPORT, TABLE 19)",
                title="4-DOF Similarity & UC-CMC Saturate the Exact Injected Oracle Ceiling Within 0.13 HOTA",
                subtitle=lambda t, wo=w_orc, cn=cname, wv=Wv, hv=Hv: (
                    f"{cn} (L4: med 34.8 px/f, 1.05 deg/f) | Frame {t+1}/100: "
                    f"shift={float(np.hypot(*((wo[t] @ np.array([wv/2, hv/2, 1.0]))[:2] - np.array([wv/2, hv/2])))):.1f} px, "
                    f"roll={abs(math.degrees(math.atan2(wo[t,1,0], wo[t,0,0]))):.2f} deg"
                ),
                seq=vseq, vframes=vframes, t0=0, t1=T, trail=6,
                arms=[
                    ("No CMC (L4 Split: 8.1% HOTA)", C_RED, p_off, "3,343 split IDSW (collapse)"),
                    ("2-DOF Phase Corr. (33.7% HOTA)", C_AMB, p_pc, "Unmodeled roll drifts at edges"),
                    ("UC-CMC Ours (40.6% HOTA)", C_TEL, p_uc, "Trails Oracle by <= 0.13 pts"),
                    ("Exact Oracle Ceiling (40.7% HOTA)", C_BLU, p_orc, "True injected similarity warp"),
                ],
            ))
        render_4panel_scenes(sc_vcam, "clip6_virtual_cam_L4.mp4", in_fps=12)

    # 7. Clip 7: Low-FPS stride k=8 fallback & radial lever-arm gating (2 sequences)
    if want("7"):
        sc_k8 = []
        for sname, a0, a1, tid in [("uav0000249_00001_v", 5, 48, "7A"), ("uav0000077_00720_v", 15, 68, "7B")]:
            sq8 = vd_s8[sname]
            fst8 = uc_frame_stats("visdrone", "test-dev_s8", "v11l_1280", sq8, uc_arm("uc_fcb"))
            st_raw8 = np.load(cache_k8 / "cmc" / "v11l_1280" / "uc_stats" / f"{sname}.npy")
            n_fail = int(np.sum(st_raw8[1:, 0] != 0))

            def make_gate8(fst_list):
                def g_for_t(t):
                    st = fst_list[t]
                    if st is None:
                        return None
                    return lambda cx, cy: 2.0 * math.sqrt(max(float(uccmc.position_var(np.array([cx, cy]), st)), 0.0))
                return g_for_t

            def make_pbar8(fst_list, W, H):
                def p_for_t(t):
                    st = fst_list[t]
                    if st is None:
                        return np.array([W / 2.0, H / 2.0])
                    return np.asarray(st.get("pbar", st.get("c0", [W / 2.0, H / 2.0])), float)
                return p_for_t

            sc_k8.append(dict(
                tag=f"DYNAMIC SEQUENCE {tid}  |  LOW-FRAME-RATE STRIDE k=8 (EVERY 8TH FRAME, TABLE 18a)",
                title="Phase-Correlation Failure Fallback & Radial Lever-Arm Gate [Eq. (12)]",
                subtitle=f"Sequence {sname} (k=8, {n_fail} RANSAC failure steps): All 8 IoU trackers gain significantly (+0.80..+1.68 HOTA, p<=0.0013)",
                seq=sq8, dose=load_dose(sname, cache_k8), t0=a0, t1=min(a1, sq8.T), trail=4,
                dose_label=f"k=8 inter-step dose d_t ({sname})",
                note="Cyan outer boxes show live +2*sqrt(v(c)) lever-arm gates; '+' marks inlier centroid",
                arms=[
                    ("k=8: No CMC", C_RED, load_mot_txt(run_s8 / "bytetrack__off" / f"{sname}.txt"), "Severe 8x jump loss"),
                    ("k=8: Standard SOF (Reject -> I)", C_AMB, load_mot_txt(run_s8 / "bytetrack__sof" / f"{sname}.txt"), "RANSAC fail returns Identity"),
                    ("k=8: Frozen UC-CMC (Ours)", C_TEL, load_mot_txt(run_s8 / "bytetrack__uc_fcb_k2" / f"{sname}.txt"), "PC fallback + radial gate",
                     make_gate8(fst8), make_pbar8(fst8, sq8.W, sq8.H)),
                ],
            ))
        render_3panel_scenes(sc_k8, "clip7_k8_lowfps.mp4", in_fps=6)

    # 8. Clip 8: Warp rotation noise sigma=2 deg/frame vs equal-median constant gate (+24.35 px)
    if want("8"):
        sc_noise = []
        for sname, a0, a1, tid, dh_str in [
            ("uav0000355_00001_v", 15, 130, "8A", "25.6% -> 34.4% (+8.8 HOTA), IDSW 482 -> 207"),
            ("uav0000161_00000_v", 20, 135, "8B", "38.8% -> 47.3% (+8.5 HOTA), IDSW 282 -> 112"),
        ]:
            sqn = vd[sname]
            fst_n2 = uc_frame_stats("visdrone", "test-dev", "v11l_1280", sqn, uc_arm("ucn2"))

            def const_gate_t(_t):
                return lambda _cx, _cy: 24.35

            def radial_gate_t(fst_list):
                def g_for_t(t):
                    st = fst_list[t]
                    if st is None:
                        return None
                    return lambda cx, cy: 2.0 * math.sqrt(max(float(uccmc.position_var(np.array([cx, cy]), st)), 0.0))
                return g_for_t

            def pbar_n(fst_list, W, H):
                def p_for_t(t):
                    st = fst_list[t]
                    if st is None:
                        return np.array([W / 2.0, H / 2.0])
                    return np.asarray(st.get("pbar", [W / 2.0, H / 2.0]), float)
                return p_for_t

            sc_noise.append(dict(
                tag=f"DYNAMIC SEQUENCE {tid}  |  WARP ROTATION NOISE (SIGMA = 2 DEG/FRAME) VS. CONSTANT GATE (TABLE 18b)",
                title="Quadratic Lever-Arm Gate Outperforms Equal-Median Constant Gate (+24.4 px)",
                subtitle=f"Sequence {sname}: {dh_str}  |  Split ByteTrack: 32.0 (SOF+noise) vs. 34.3 (Const) vs. 36.5 (UC-CMC, 17/17 seqs, p<0.001)",
                seq=sqn, dose=load_dose(sname), t0=a0, t1=min(a1, sqn.T), trail=8,
                note="Middle: uniform +24.4 px box inflation; Right: tight near '+' centroid, wide at periphery",
                arms=[
                    ("SOF + 2 deg/f Noise", C_RED, load_mot_txt(run_uc / "bytetrack__sof_n2" / f"{sname}.txt"), "Split HOTA 32.0%"),
                    ("Equal-Median Const. Gate (+24.4 px)", C_AMB, load_mot_txt(run_uc / "bytetrack__ucg2_24.35" / f"{sname}.txt"), "Split HOTA 34.3%",
                     const_gate_t),
                    ("UC-CMC Lever-Arm Gate [Eq. (12)]", C_TEL, load_mot_txt(run_uc / "bytetrack__ucn2" / f"{sname}.txt"), "Split HOTA 36.5% (17/17*)",
                     radial_gate_t(fst_n2), pbar_n(fst_n2, sqn.W, sqn.H)),
                ],
            ))
        render_3panel_scenes(sc_noise, "clip8_noise_leverarm.mp4", in_fps=15)
    print("ALL_REMOTE_CLIPS_DONE", flush=True)


if __name__ == "__main__":
    main()
