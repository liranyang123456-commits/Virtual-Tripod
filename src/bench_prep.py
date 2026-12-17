#!/usr/bin/env python3
"""Stage A of the standard-protocol benchmark: per-sequence caches.

For every sequence of <dataset>/<split>:
  det/<det_tag>/<seq>.npz   detections, rows [x1 y1 x2 y2 conf cls] per frame
                            (cls = dataset category id), conf >= 0.05
  dose/<seq>.npz            phase-correlation global translation per frame
                            (vx, vy, response; 256-px grayscale; full-res px)
  cmc/<det_tag>/<method>/<seq>.npy  (T, 3, 3) per-frame warps, frame k maps
                            frame k-1 coordinates to frame k; warps[0] = I

CMC methods
  sof, sof_blind, ecc, orb, sift : BoxMOT 26 estimators, called exactly as a
        live tracker calls them (current frame + detection mask, conf>=0.1;
        sof_blind gets no mask)
  pc   : phase-correlation translation (2 DOF)
  sift_pa4 / sift_aff6 / sift_h8 : one gated SIFT match set per frame pair
        (640 px), fitted with a 4-DOF partial affine, 6-DOF affine or 8-DOF
        homography (RANSAC 2 px); implausible fits (centre displacement
        disagreeing with the phase-correlation measurement) and failures
        hold the previous warp
"""
import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import bench_data

CACHE = Path(os.environ.get("BENCH_CACHE", "/data/work/bench_cache"))
DOSE_W = 256
SZ = 640
MASK_CONF = 0.1
BOXMOT_CMC = ("sof", "sof_blind", "sof_oracle", "ecc", "orb", "sift")
SIFT_CMC = ("sift_pa4", "sift_aff6", "sift_h8")
ALL_CMC = BOXMOT_CMC + ("pc",) + SIFT_CMC


def cache_dir(dataset, split):
    return CACHE / f"{dataset}_{split}"


def load_frames(seq):
    with ThreadPoolExecutor(16) as ex:
        return list(ex.map(cv2.imread, seq.frames))


# ----------------------------------------------------------- detection
def detect(seq, frames, weights, imgsz, cls_offset, batch=16):
    from ultralytics import YOLO
    model = YOLO(weights)
    out = []
    for i in range(0, len(frames), batch):
        res = model.predict(frames[i:i + batch], imgsz=imgsz, conf=0.05,
                            iou=0.7, max_det=1000, half=True, verbose=False)
        for r in res:
            b = r.boxes
            if len(b):
                d = np.concatenate([b.xyxy.cpu().numpy(),
                                    b.conf.cpu().numpy()[:, None],
                                    b.cls.cpu().numpy()[:, None] + cls_offset],
                                   1).astype(np.float32)
                d = d[(d[:, 2] > d[:, 0]) & (d[:, 3] > d[:, 1])]
            else:
                d = np.zeros((0, 6), np.float32)
            out.append(d)
    return out


def save_dets(path, dets):
    lens = np.array([len(d) for d in dets])
    np.savez_compressed(path, lens=lens, rows=np.concatenate(dets, 0)
                        if lens.sum() else np.zeros((0, 6), np.float32))


def load_dets(path):
    z = np.load(path)
    rows, lens = z["rows"], z["lens"]
    return np.split(rows, np.cumsum(lens)[:-1])


# ----------------------------------------------------------- dose
def even_dft_size(n):
    """Smallest m >= n whose OpenCV optimal DFT size is even."""
    m = n
    while cv2.getOptimalDFTSize(m) % 2:
        m += 1
    return m


def phase_dose(frames, W, H):
    """Global translation between consecutive frames (px, full resolution).

    cv2.phaseCorrelate is biased by +0.5 px along an axis whose optimal
    DFT size is odd (identical 256x135 images give (0, 0.5)); 1024x540
    UAVDT frames shrink to 135 rows. Such frames are padded at the bottom
    with replicated rows (suppressed by the Hanning window) to a row count
    with an even DFT size. VisDrone frames all shrink to 256x144 (even DFT
    size) and are unaffected."""
    sw, sh = DOSE_W, max(1, round(H * DOSE_W / W))
    pad = even_dft_size(sh) - sh
    small = []
    for im in frames:
        g = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (sw, sh),
                       interpolation=cv2.INTER_AREA)
        if pad:
            g = cv2.copyMakeBorder(g, 0, pad, 0, 0, cv2.BORDER_REPLICATE)
        small.append(g.astype(np.float32))
    if cv2.getOptimalDFTSize(sw) % 2:
        raise ValueError("DOSE_W must have an even DFT size")
    win = cv2.createHanningWindow((sw, sh + pad), cv2.CV_32F)
    f = W / sw
    n = len(small)
    vx, vy, rp = (np.full(n, np.nan) for _ in range(3))
    for k in range(1, n):
        (dx, dy), r = cv2.phaseCorrelate(small[k - 1], small[k], win)
        vx[k], vy[k], rp[k] = dx * f, dy * f, r
    return vx, vy, rp


# ----------------------------------------------------------- CMC
def to3(H):
    H = np.asarray(H, np.float64)
    return np.vstack([H, [0, 0, 1]]) if H.shape == (2, 3) else H


def oracle_boxes(seq):
    """All annotated objects per frame (VisDrone categories 1-10 / UAVDT
    vehicles): the mask of the oracle-gated arm."""
    if "visdrone" in seq.frames[0].lower():
        root = os.path.dirname(os.path.dirname(os.path.dirname(seq.frames[0])))
        a = np.loadtxt(f"{root}/annotations/{seq.name}.txt", delimiter=",",
                       ndmin=2)
        a = a[(a[:, 4] > 0) & (a[:, 5] > 0) & np.isin(a[:, 7], range(1, 11))]
        rows = np.stack([a[:, 0] - 1, a[:, 2], a[:, 3], a[:, 2] + a[:, 4],
                         a[:, 3] + a[:, 5]], 1)
    else:
        rows = np.concatenate([seq.gt[:, [0, 2, 3, 4, 5]], seq.ign], 0)
    out = [np.zeros((0, 4))] * seq.T
    for t in np.unique(rows[:, 0]).astype(int):
        if 0 <= t < seq.T:
            out[t] = rows[rows[:, 0] == t, 1:5]
    return out


def warps_boxmot(method, frames, dets, seq=None):
    from boxmot.trackers.common.motion.cmc.registry import get_cmc_method
    cv2.setRNGSeed(0)                    # RANSAC reproducibility (as E5)
    base = method.split("_")[0]          # sof_blind / sof_oracle -> sof
    cmc = get_cmc_method(base)()
    orc = oracle_boxes(seq) if method.endswith("_oracle") else None
    out = []
    for k, im in enumerate(frames):
        d = dets[k]
        if method.endswith("_blind"):
            m = None
        elif orc is not None:
            m = orc[k].astype(np.float64)
        else:
            m = d[d[:, 4] >= MASK_CONF, :4].astype(np.float64)
        out.append(to3(cmc.apply(im, m)))
    return np.stack(out)


def centre_shift(H, W, Hh):
    c = np.array([W / 2, Hh / 2, 1.0])
    q = H @ c
    return q[:2] / q[2] - c[:2]


def plausible(H, W, Hh, vpc, resp):
    if not np.isfinite(resp) or resp < 0.2:
        return True
    return float(np.hypot(*(centre_shift(H, W, Hh) - vpc))) <= \
        max(6.0, 1.5 * float(np.hypot(*vpc)))


def warps_sift(frames, dets, W, Hh, vx, vy, rp):
    n = len(frames)
    sx = SZ / W
    sh = max(1, round(Hh * sx))
    S = np.diag([W / SZ, Hh / sh, 1.0])
    Si = np.linalg.inv(S)
    sift = cv2.SIFT_create(nfeatures=6000)
    bf = cv2.BFMatcher()
    feats = []
    for im in frames:
        g = cv2.cvtColor(cv2.resize(im, (SZ, sh), interpolation=cv2.INTER_AREA),
                         cv2.COLOR_BGR2GRAY)
        kp, des = sift.detectAndCompute(g, None)
        pts = np.float32([p.pt for p in kp]) if kp else np.zeros((0, 2))
        feats.append((pts, des))
    out = {m: [np.eye(3)] for m in SIFT_CMC}
    stats = {m: {"ok": 0, "hold": 0} for m in SIFT_CMC}
    for k in range(1, n):
        vpc = np.array([vx[k], vy[k]])
        (p1, d1), (p2, d2) = feats[k - 1], feats[k]
        fits = {}
        if d1 is not None and d2 is not None and len(p1) >= 10 \
                and len(p2) >= 10:
            # gate: drop previous-frame keypoints inside (dilated) boxes
            d = dets[k - 1]
            d = d[d[:, 4] >= MASK_CONF]
            keep = np.ones(len(p1), bool)
            if len(d):
                b = d[:, :4] * sx
                x, y = p1[:, 0:1], p1[:, 1:2]
                inside = ((x >= b[:, 0] - 6) & (x <= b[:, 2] + 6) &
                          (y >= b[:, 1] - 6) & (y <= b[:, 3] + 6))
                keep = ~inside.any(1)
            idx = np.flatnonzero(keep)
            if len(idx) >= 10:
                good = []
                for kn in bf.knnMatch(d1[idx], d2, k=2):
                    if len(kn) == 2 and kn[0].distance < 0.75 * kn[1].distance:
                        good.append(kn[0])
                if len(good) >= 10:
                    q1 = np.float32([p1[idx[g.queryIdx]] for g in good])
                    q2 = np.float32([p2[g.trainIdx] for g in good])
                    try:
                        A, ia = cv2.estimateAffinePartial2D(
                            q1, q2, method=cv2.RANSAC,
                            ransacReprojThreshold=2.0)
                        if A is not None and ia is not None and ia.sum() >= 10:
                            fits["sift_pa4"] = to3(A)
                        A, ia = cv2.estimateAffine2D(
                            q1, q2, method=cv2.RANSAC,
                            ransacReprojThreshold=2.0)
                        if A is not None and ia is not None and ia.sum() >= 10:
                            fits["sift_aff6"] = to3(A)
                        Hm, ih = cv2.findHomography(q1, q2, cv2.RANSAC, 2.0)
                        if Hm is not None and ih is not None and ih.sum() >= 10:
                            fits["sift_h8"] = Hm / Hm[2, 2]
                    except cv2.error:
                        pass
        for m in SIFT_CMC:
            H = fits.get(m)
            if H is not None:
                H = S @ H @ Si
                if not (0.3 < abs(np.linalg.det(H[:2, :2])) < 3.0
                        and plausible(H, W, Hh, vpc, rp[k])):
                    H = None
            if H is None:
                out[m].append(out[m][-1])
                stats[m]["hold"] += 1
            else:
                out[m].append(H)
                stats[m]["ok"] += 1
    return {m: np.stack(v) for m, v in out.items()}, stats


def warps_pc(vx, vy):
    W = [np.eye(3)]
    for k in range(1, len(vx)):
        W.append(np.array([[1, 0, vx[k]], [0, 1, vy[k]], [0, 0, 1.0]]))
    return np.stack(W)


# ----------------------------------------------------------- driver
def process(job):
    (dataset, split, name, det_tag, weights, imgsz, cls_offset, methods,
     gpu_lock) = job
    seq = [s for s in bench_data.load(dataset, split) if s.name == name][0]
    root = cache_dir(dataset, split)
    dpath = root / "det" / det_tag / f"{name}.npz"
    dose_p = root / "dose" / f"{name}.npz"
    todo = [m for m in methods
            if not (root / "cmc" / det_tag / m / f"{name}.npy").exists()]
    if dpath.exists() and dose_p.exists() and not todo:
        return name, "cached"
    t0 = time.time()
    frames = load_frames(seq)
    if not dpath.exists():
        dpath.parent.mkdir(parents=True, exist_ok=True)
        with gpu_lock:
            dets = detect(seq, frames, weights, imgsz, cls_offset)
        save_dets(dpath, dets)
    dets = load_dets(dpath)
    if not dose_p.exists():
        dose_p.parent.mkdir(parents=True, exist_ok=True)
        vx, vy, rp = phase_dose(frames, seq.W, seq.H)
        np.savez(dose_p, vx=vx, vy=vy, resp=rp)
    z = np.load(dose_p)
    vx, vy, rp = z["vx"], z["vy"], z["resp"]
    info = {}
    sift_needed = [m for m in todo if m in SIFT_CMC]
    if sift_needed:
        ws, st = warps_sift(frames, dets, seq.W, seq.H, vx, vy, rp)
        for m in SIFT_CMC:
            p = root / "cmc" / det_tag / m / f"{name}.npy"
            p.parent.mkdir(parents=True, exist_ok=True)
            np.save(p, ws[m])
        info["sift"] = st
    for m in todo:
        if m in SIFT_CMC:
            continue
        p = root / "cmc" / det_tag / m / f"{name}.npy"
        p.parent.mkdir(parents=True, exist_ok=True)
        w = (warps_pc(vx, vy) if m == "pc"
             else warps_boxmot(m, frames, dets, seq))
        np.save(p, w)
    return name, f"done {time.time() - t0:.0f}s {info}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--det-tag", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--cls-offset", type=int, default=1,
                    help="dataset category = detector class + offset")
    ap.add_argument("--cmc", default=",".join(ALL_CMC))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    import multiprocessing as mp
    mp.set_start_method("spawn", force=True)
    seqs = [s.name for s in bench_data.load(a.dataset, a.split)]
    if a.only:
        seqs = [s for s in seqs if s in a.only.split(",")]
    methods = [m for m in a.cmc.split(",") if m]
    mgr = mp.Manager()
    lock = mgr.Lock()
    jobs = [(a.dataset, a.split, s, a.det_tag, a.weights, a.imgsz,
             a.cls_offset, methods, lock) for s in seqs]
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(a.workers) as ex:
        for name, msg in ex.map(process, jobs):
            print(f"[{name}] {msg}", flush=True)
    print("PREP_DONE", flush=True)


if __name__ == "__main__":
    main()
