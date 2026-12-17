#!/usr/bin/env python3
"""Controlled camera-motion injection on real calm VisDrone sequences + Oracle CMC ceiling.

Unlike frame subsampling (which multiplies both camera and object motion),
this experiment keeps the real moving-object video fixed and moves a smaller
virtual camera viewport (0.72x width/height) inside each frame along a known
similarity trajectory M_t (translation + in-plane rotation, strictly in-bounds
with zero black borders and zero stitching seams).

For each dose level (L0_base .. L4_extreme), on the exact same rendered frames:
  1. Re-run YOLO11l (@ 1280) on GPU on the rendered virtual frames (in memory).
  2. Transform GT & ignore boxes by M_t (keeping boxes with >=50% area inside
     the viewport, clipped to the viewport).
  3. Run paired CMC arms on ByteTrack, OC-SORT, and BoT-SORT:
       - off    : no CMC
       - pc     : 2-DOF phase correlation
       - sof    : BoxMOT SOF (exact similarity projection)
       - uc_fcb : UC-CMC (SOF + PC fallback + Prop. 4 covariance & gate, k=2,
                  frozen val calibration)
       - oracle : exact injected inter-frame similarity M_t @ W_orig_t @ M_{t-1}^{-1}
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import cv2
import numpy as np

import bench_data
import bench_eval
import bench_prep as P
import uccmc
from bench_track import run_tracking
from bench_warp_variants import to_sim

CALM_SEQS = [
    "uav0000161_00000_v",   # 960x540,   med=0.41, p90=0.78
    "uav0000073_04464_v",   # 1920x1080, med=0.43, p90=0.75
    "uav0000297_02761_v",   # 1904x1071, med=0.74, p90=1.60
    "uav0000188_00000_v",   # 960x540,   med=0.31, p90=0.98
    "uav0000073_00600_v",   # 1920x1080, med=0.34, p90=2.40
]

LEVELS = {
    "L0_base":    (0.000, 0.000, 0.0, 0.000),
    "L1_mild":    (0.030, 0.018, 1.0, 0.022),
    "L2_mod":     (0.055, 0.028, 2.2, 0.035),
    "L3_high":    (0.072, 0.048, 3.4, 0.055),
    "L4_extreme": (0.080, 0.078, 4.5, 0.082),
}


def virtual_camera_matrices(T, W, H, params, seed=0, crop_ratio=0.72):
    Wv = int(round(W * crop_ratio)) // 2 * 2
    Hv = int(round(H * crop_ratio)) // 2 * 2
    cx0, cy0 = W / 2.0, H / 2.0
    cxv, cyv = Wv / 2.0, Hv / 2.0
    amp_f, f_t, rot_deg, f_r = params
    ax = amp_f * W
    ay = amp_f * H * 0.72
    ph_x = (seed * 1.3 + 0.4) * math.pi
    ph_y = (seed * 2.1 + 1.1) * math.pi
    ph_r = (seed * 0.7 + 0.2) * math.pi

    Ms = []
    for t in range(T):
        if amp_f == 0.0 and rot_deg == 0.0:
            ux, uy, th = 0.0, 0.0, 0.0
        else:
            ux = ax * (0.70 * math.sin(2 * math.pi * f_t * t + ph_x)
                       + 0.30 * math.sin(2 * math.pi * (1.73 * f_t) * t + ph_y))
            uy = ay * (0.70 * math.cos(2 * math.pi * (0.87 * f_t) * t + ph_y)
                       + 0.30 * math.sin(2 * math.pi * (1.51 * f_t) * t + ph_x))
            th = math.radians(rot_deg) * (
                0.70 * math.sin(2 * math.pi * f_r * t + ph_r)
                + 0.30 * math.cos(2 * math.pi * (1.61 * f_r) * t + ph_x))
        c, s = math.cos(th), math.sin(th)
        T1 = np.array([[1.0, 0.0, -(cx0 + ux)], [0.0, 1.0, -(cy0 + uy)], [0.0, 0.0, 1.0]])
        R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        T2 = np.array([[1.0, 0.0, cxv], [0.0, 1.0, cyv], [0.0, 0.0, 1.0]])
        M = T2 @ R @ T1
        Minv = np.linalg.inv(M)
        vc = np.array([[0, 0, 1], [Wv, 0, 1], [Wv, Hv, 1], [0, Hv, 1]], np.float64).T
        oc = Minv @ vc
        assert oc[0].min() >= -1.0 and oc[0].max() <= W + 1.0
        assert oc[1].min() >= -1.0 and oc[1].max() <= H + 1.0
        Ms.append(M)
    return Wv, Hv, np.stack(Ms)


def warp_boxes_xyxy(boxes, M, Wv, Hv, min_vis=0.5):
    if len(boxes) == 0:
        return np.zeros((0, 4), np.float64), np.zeros(0, bool)
    b = np.asarray(boxes, np.float64)
    corners = np.stack([
        np.stack([b[:, 0], b[:, 1]], 1),
        np.stack([b[:, 2], b[:, 1]], 1),
        np.stack([b[:, 2], b[:, 3]], 1),
        np.stack([b[:, 0], b[:, 3]], 1),
    ], 1)
    A, t = M[:2, :2], M[:2, 2]
    wc = np.einsum("ij,nkj->nki", A, corners) + t
    x1, y1 = wc[:, :, 0].min(1), wc[:, :, 1].min(1)
    x2, y2 = wc[:, :, 0].max(1), wc[:, :, 1].max(1)
    raw_area = np.maximum((x2 - x1) * (y2 - y1), 1e-6)
    cx1, cy1 = np.clip(x1, 0.0, Wv), np.clip(y1, 0.0, Hv)
    cx2, cy2 = np.clip(x2, 0.0, Wv), np.clip(y2, 0.0, Hv)
    vis_area = np.maximum(0.0, cx2 - cx1) * np.maximum(0.0, cy2 - cy1)
    keep = (vis_area / raw_area >= min_vis) & ((cx2 - cx1) >= 2.0) & ((cy2 - cy1) >= 2.0)
    return np.stack([cx1, cy1, cx2, cy2], 1)[keep], keep


def transform_seq_annotations(seq, Ms, Wv, Hv, max_frames):
    gt_out, ign_out = [], []
    for t in range(max_frames):
        M = Ms[t]
        g = seq.gt[seq.gt[:, 0] == t]
        if len(g):
            wb, keep = warp_boxes_xyxy(g[:, 2:6], M, Wv, Hv, min_vis=0.5)
            if len(wb):
                gk = g[keep].copy()
                gk[:, 2:6] = wb
                gt_out.append(gk)
        ig = seq.ign[seq.ign[:, 0] == t]
        if len(ig):
            wi, keep = warp_boxes_xyxy(ig[:, 1:5], M, Wv, Hv, min_vis=0.25)
            if len(wi):
                ik = ig[keep].copy()
                ik[:, 1:5] = wi
                ign_out.append(ik)
    gt_arr = np.concatenate(gt_out, 0) if gt_out else np.zeros((0, 7), np.float64)
    ign_arr = np.concatenate(ign_out, 0) if ign_out else np.zeros((0, 5), np.float64)
    return bench_data.Seq(
        name=seq.name, frames=seq.frames[:max_frames], W=Wv, H=Hv,
        gt=gt_arr, ign=ign_arr, classes=seq.classes,
        attrs=seq.attrs, ign_rule=seq.ign_rule, agnostic=seq.agnostic,
    )


def eval_clip_cpu(job):
    cv2.setNumThreads(1)
    name, s_idx, lvl, params, max_frames, dets_path, trackers, cal = job
    t0 = time.time()
    seq = [s for s in bench_data.load("visdrone", "test-dev") if s.name == name][0]
    T = min(seq.T, max_frames)
    Wv, Hv, Ms = virtual_camera_matrices(T, seq.W, seq.H, params, seed=s_idx + 1)
    vframes = [
        cv2.warpAffine(cv2.imread(seq.frames[t]), Ms[t, :2, :3], (Wv, Hv),
                       flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        for t in range(T)
    ]
    vseq = transform_seq_annotations(seq, Ms, Wv, Hv, T)
    dets = P.load_dets(Path(dets_path))

    orig_sof_p = P.cache_dir("visdrone", "test-dev") / "cmc" / "v11l_1280" / "sof" / f"{name}.npy"
    W_orig = np.load(orig_sof_p)[:T].astype(np.float64)

    vx, vy, rp = P.phase_dose(vframes, Wv, Hv)
    w_pc = P.warps_pc(vx, vy)
    masks = [d[d[:, 4] >= P.MASK_CONF, :4].astype(np.float64) for d in dets]
    w_sof_raw, stats = uccmc.record_sof_stats(vframes, masks)
    w_sof = to_sim(w_sof_raw)
    w_ucf, bad = uccmc.fallback_warps(w_sof, w_pc, stats[:, 0])
    var_fb = cal["fallback_var_work2"] * (Wv / 256.0) ** 2
    fstats = uccmc.frame_stats(stats, bad, Wv, Hv, var_fb, cal["fallback_rot2_rad2"])

    w_oracle = [np.eye(3, dtype=np.float64)]
    for t in range(1, T):
        w_oracle.append(Ms[t] @ W_orig[t] @ np.linalg.inv(Ms[t - 1]))
    w_oracle = to_sim(np.stack(w_oracle))

    c_v = np.array([Wv / 2.0, Hv / 2.0, 1.0])
    d_orc = np.hypot(*(((w_oracle[1:] @ c_v)[:, :2] - c_v[:2]).T))
    d_pc = np.nan_to_num(np.hypot(vx[1:], vy[1:]))
    c_err_sof = np.hypot(*(((w_sof[1:] - w_oracle[1:]) @ c_v)[:, :2]).T)
    c_err_pc = np.hypot(*(((w_pc[1:] - w_oracle[1:]) @ c_v)[:, :2]).T)
    rot_orc = np.degrees(np.arctan2(w_oracle[1:, 1, 0], w_oracle[1:, 0, 0]))
    rot_sof = np.degrees(np.arctan2(w_sof[1:, 1, 0], w_sof[1:, 0, 0]))
    rot_err_sof = np.abs(rot_sof - rot_orc)
    diag = {
        "T": T, "Wv": Wv, "Hv": Hv, "n_gt": int(len(vseq.gt)),
        "oracle_shift_med_px": float(np.median(d_orc)),
        "oracle_shift_p90_px": float(np.percentile(d_orc, 90)),
        "oracle_rot_med_deg": float(np.median(np.abs(rot_orc))),
        "pc_dose_med_px": float(np.median(d_pc)),
        "sof_fail_rate": float(bad[1:].mean()),
        "sof_centre_err_med_px": float(np.median(c_err_sof)),
        "sof_centre_err_p90_px": float(np.percentile(c_err_sof, 90)),
        "sof_rot_err_med_deg": float(np.median(rot_err_sof)),
        "sof_rot_err_p90_deg": float(np.percentile(rot_err_sof, 90)),
        "pc_centre_err_med_px": float(np.median(c_err_pc)),
    }

    arms = ["off", "pc", "sof", "uc_fcb", "oracle"]
    warp_map = {
        "off": (None, None),
        "pc": (w_pc, None),
        "sof": (w_sof, None),
        "uc_fcb": (w_ucf, fstats),
        "oracle": (w_oracle, None),
    }
    res = {tr: {} for tr in trackers}
    for tr in trackers:
        for arm in arms:
            w_use, fs_use = warp_map[arm]
            cmc_arg = "uc_fcb" if arm == "uc_fcb" else ("off" if arm == "off" else "sof")
            pred = run_tracking(tr, cmc_arg, vseq, dets, w_use, {}, False, fstats=fs_use)
            ev = bench_eval.eval_sequence(
                vseq.gt, vseq.ign, pred[:, :7], vseq.T, vseq.W, vseq.H,
                vseq.classes, ign_rule=vseq.ign_rule)
            res[tr][arm] = ev
    return name, lvl, diag, res, round(time.time() - t0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="/data/work/runs/v11l_1280/weights/best.pt")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--max-frames", type=int, default=100)
    ap.add_argument("--seqs", default=",".join(CALM_SEQS))
    ap.add_argument("--trackers", default="bytetrack,ocsort,botsort")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="/data/work/bench_runs/canvas_oracle_report.json")
    a = ap.parse_args()

    cv2.setNumThreads(1)
    from ultralytics import YOLO
    yolo = YOLO(a.weights)
    cal = json.loads((P.CACHE / "uccmc_calib_visdrone_v11l_1280.json").read_text())
    all_seqs = {s.name: s for s in bench_data.load("visdrone", "test-dev")}
    seq_names = [s for s in a.seqs.split(",") if s in all_seqs]
    trackers = a.trackers.split(",")
    arms = ["off", "pc", "sof", "uc_fcb", "oracle"]
    det_cache_dir = Path("/tmp/canvas_oracle_dets")
    det_cache_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    jobs = []
    # Stage 1: fast batched GPU detection for all (seq, level) clips
    for s_idx, name in enumerate(seq_names):
        seq = all_seqs[name]
        T = min(seq.T, a.max_frames)
        raw_frames = [cv2.imread(p) for p in seq.frames[:T]]
        for lvl, params in LEVELS.items():
            dp = det_cache_dir / f"{name}__{lvl}.npz"
            if not dp.exists():
                Wv, Hv, Ms = virtual_camera_matrices(T, seq.W, seq.H, params, seed=s_idx + 1)
                vframes = [
                    cv2.warpAffine(raw_frames[t], Ms[t, :2, :3], (Wv, Hv),
                                   flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
                    for t in range(T)
                ]
                dets = []
                for i in range(0, T, 16):
                    res = yolo.predict(vframes[i:i + 16], imgsz=a.imgsz, conf=0.05,
                                       iou=0.7, max_det=1000, device=0, half=True, verbose=False)
                    for r in res:
                        b = r.boxes
                        if len(b):
                            d = np.concatenate([
                                b.xyxy.cpu().numpy(),
                                b.conf.cpu().numpy()[:, None],
                                b.cls.cpu().numpy()[:, None] + 1,
                            ], 1).astype(np.float32)
                        else:
                            d = np.zeros((0, 6), np.float32)
                        dets.append(d)
                P.save_dets(dp, dets)
            jobs.append((name, s_idx, lvl, params, a.max_frames, str(dp), trackers, cal))
    print(f"GPU_DET_DONE ({len(jobs)} clips) in {time.time()-t_start:.1f}s", flush=True)
    del yolo

    # Stage 2: parallel CPU tracking & TrackEval
    evals = {lvl: {tr: {arm: {} for arm in arms} for tr in trackers} for lvl in LEVELS}
    dose_diag = {lvl: {} for lvl in LEVELS}
    with ProcessPoolExecutor(a.workers) as ex:
        for name, lvl, diag, res, secs in ex.map(eval_clip_cpu, jobs):
            dose_diag[lvl][name] = diag
            for tr in trackers:
                for arm in arms:
                    evals[lvl][tr][arm][name] = res[tr][arm]
            print(f"[{name}/{lvl}] med_shift={diag['oracle_shift_med_px']:.1f}px "
                  f"med_rot={diag['oracle_rot_med_deg']:.2f}deg "
                  f"sof_fail={100*diag['sof_fail_rate']:.1f}% ({secs}s)", flush=True)

    summary = {"seqs": seq_names, "max_frames": a.max_frames, "levels": {}}
    for lvl in LEVELS:
        lvl_out = {
            "diag_per_seq": dose_diag[lvl],
            "diag_median": {
                k: float(np.median([d[k] for d in dose_diag[lvl].values()]))
                for k in ("oracle_shift_med_px", "oracle_rot_med_deg", "pc_dose_med_px",
                          "sof_fail_rate", "sof_centre_err_med_px", "sof_rot_err_med_deg")
            },
            "trackers": {},
        }
        print(f"\n=== LEVEL {lvl} (med shift {lvl_out['diag_median']['oracle_shift_med_px']:.1f}px, "
              f"rot {lvl_out['diag_median']['oracle_rot_med_deg']:.2f}deg, "
              f"SOF fail {100*lvl_out['diag_median']['sof_fail_rate']:.1f}%) ===")
        for tr in trackers:
            lvl_out["trackers"][tr] = {}
            for arm in arms:
                per = evals[lvl][tr][arm]
                det = bench_eval.summary(bench_eval.combine(per, "det"))
                per_seq = {n: bench_eval.summary(bench_eval.combine({n: r}, "det"))
                           for n, r in per.items()}
                lvl_out["trackers"][tr][arm] = {"det": det, "per_seq": per_seq}
            print(f"  {tr:10s}: " + " | ".join(
                f"{arm}={100*lvl_out['trackers'][tr][arm]['det']['HOTA']:.2f}"
                f"(IDSW={lvl_out['trackers'][tr][arm]['det']['IDSW']})"
                for arm in arms), flush=True)
        summary["levels"][lvl] = lvl_out

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(summary, indent=1))
    print(f"CANVAS_ORACLE_DONE in {time.time()-t_start:.0f}s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
