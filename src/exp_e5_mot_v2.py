#!/usr/bin/env python3
"""E5 v2: VisDrone-VID-val MOT - OcSort x CMC gating arms, all sequences.

Arms
  off    : use_cmc=False
  naive  : SOF camera-motion compensation, mask = 2% border crop only
  gated  : SOF, mask excludes detector boxes (boxmot-26 default behaviour)
  oracle : SOF, mask excludes GT boxes of the current frame (upper bound)

Detector (YOLOv8n best.pt, conf 0.25, imgsz 1024) runs once per sequence
and is cached, so every arm sees identical detections.

Per-frame ego dose is measured independently of the tracker by phase
correlation on 256-px grayscale frames -> (dx, dy) px/frame at full scale.
The SOF warp of each CMC arm is logged as a cross-check.

Outputs (in --out-dir): <seq>.json (metrics, per-frame events, dose),
<seq>_tracks.pkl (tracks + motmetrics accumulators); detector cache in
--cache-dir; pooled summary in --out.
"""
import argparse
import glob
import json
import multiprocessing as mp
import os
import pickle
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

def vr(split):
    return (f"/data/datasets/visdrone-vid/VisDrone2019-VID-{split}/"
            f"VisDrone2019-VID-{split}")


VR = vr("val")
ARMS = ("off", "naive", "gated", "oracle")
DOSE_W = 256
IOU_GATE = 0.5
METRICS = ["mota", "idf1", "motp", "num_switches", "num_false_positives",
           "num_misses", "num_objects", "num_unique_objects",
           "precision", "recall"]
MASK = {"mode": "default", "dets": None}
TRK = {"byte": False, "det_thresh": None}      # OcSort run-time options

if not hasattr(np, "asfarray"):          # motmetrics 1.4 vs NumPy 2
    def _asfarray(a, dtype=np.float64):
        return np.asarray(a, dtype=dtype)
    np.asfarray = _asfarray

_MODEL = None


def _model():
    global _MODEL
    if _MODEL is None:
        import torch
        torch.set_num_threads(4)
        from ultralytics import YOLO
        _MODEL = YOLO("/data/work/runs/baseline/weights/best.pt")
    return _MODEL


def load_gt(ann):
    """VisDrone vid annotation -> {frame: (ids (N,), boxes (N,4) xyxy)}."""
    gt, n_ignored = {}, 0
    for ln in open(ann):
        f = ln.strip().split(",")
        if len(f) < 8:
            continue
        fid, tid = int(f[0]), int(f[1])
        x, y, w, h = map(float, f[2:6])
        score, cat = int(float(f[6])), int(f[7])
        if cat in (0, 11) or w <= 0 or h <= 0:
            continue
        if score == 0:                   # ignored in official evaluation
            n_ignored += 1
            continue
        gt.setdefault(fid, []).append((tid, x, y, x + w, y + h))
    out = {k: (np.array([t[0] for t in v], dtype=int),
               np.array([t[1:] for t in v], dtype=np.float64))
           for k, v in gt.items()}
    return out, n_ignored


def iou_matrix(a, b):
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-9)


def recall_proxy(dets, gt, conf):
    """Fraction of GT boxes with IoU>=0.5 to some detection (conf >= conf)."""
    hit = tot = 0
    for fid, (_, gb) in gt.items():
        d = dets[fid - 1]
        d = d[d[:, 4] >= conf] if len(d) else d
        tot += len(gb)
        if len(d) and len(gb):
            hit += int((iou_matrix(gb, d).max(1) >= 0.5).sum())
    return hit / max(1, tot)


def detect_all(frames, path):
    if path is not None and path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    model = _model()
    dets = []
    for im in frames:
        b = model.predict(im, verbose=False, conf=0.25, imgsz=1024)[0].boxes
        d = (np.concatenate([b.xyxy.cpu().numpy(),
                             b.conf.cpu().numpy().reshape(-1, 1),
                             b.cls.cpu().numpy().reshape(-1, 1)], axis=1)
             if len(b) else np.zeros((0, 6)))
        dets.append(np.ascontiguousarray(d, dtype=np.float64))
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(dets, f)
    return dets


def phase_dose(small, width):
    """Global translation per frame pair by phase correlation, full-scale px."""
    h, w = small[0].shape
    win = cv2.createHanningWindow((w, h), cv2.CV_32F)
    f = width / w
    n = len(small)
    vx, vy, rp = (np.full(n, np.nan) for _ in range(3))
    for k in range(1, n):
        (dx, dy), r = cv2.phaseCorrelate(np.ascontiguousarray(small[k - 1]),
                                         np.ascontiguousarray(small[k]), win)
        vx[k], vy[k], rp[k] = dx * f, dy * f, r
    return vx, vy, rp


def warp_scalar(H, W, Hh):
    """Mean image displacement of a 2x3 affine over a 5x5 interior grid."""
    xs, ys = np.linspace(0.2, 0.8, 5) * W, np.linspace(0.2, 0.8, 5) * Hh
    P = np.array([[x, y] for y in ys for x in xs])
    d = (P @ H[:2, :2].T + H[:2, 2]) - P
    a = H[:2, 0]
    return (float(np.sqrt((d ** 2).sum(1)).mean()),
            float(np.hypot(H[0, 2], H[1, 2])),
            float(np.degrees(np.arctan2(H[1, 0], H[0, 0]))),
            float(np.hypot(H[0, 0], H[1, 0])))


def install_mask_patch():
    """Route every generate_mask call through the arm-specific policy."""
    import boxmot.trackers.common.motion.cmc.base as cmc_base
    if getattr(cmc_base.BaseCMC.generate_mask, "_e5_patched", False):
        return
    orig = cmc_base.BaseCMC.generate_mask

    def gen(self, img_gray, dets=None):
        if MASK["mode"] == "border":
            dets = None
        elif MASK["mode"] == "oracle":
            dets = MASK["dets"]
        return orig(self, img_gray, dets)

    gen._e5_patched = True
    cmc_base.BaseCMC.generate_mask = gen


def make_tracker(arm):
    import dataclasses
    from boxmot.trackers.ocsort.tracker import OcSort
    from boxmot.trackers.ocsort.config import OcSortConfig
    kw = {"use_cmc": arm != "off", "cmc_method": "sof"}
    if TRK["byte"]:
        kw["use_byte"] = True
    if TRK["det_thresh"] is not None:
        kw["det_thresh"] = TRK["det_thresh"]
    cfg = dataclasses.replace(OcSortConfig(), **kw)
    return OcSort(config=cfg)


def run_arm(arm, frames, dets, gt):
    MASK["mode"] = {"naive": "border", "oracle": "oracle"}.get(arm, "default")
    MASK["dets"] = None
    cv2.setRNGSeed(0)
    tr = make_tracker(arm)
    warps = []
    if tr.cmc is not None:
        orig = tr.cmc.apply

        def logged(img, d_=None):
            H = orig(img, d_)
            warps.append(np.asarray(H, dtype=np.float64)[:2, :3].copy())
            return H
        tr.cmc.apply = logged
    Hh, W = frames[0].shape[:2]
    out = {}
    for i, im in enumerate(frames):
        if arm == "oracle":
            MASK["dets"] = gt[i + 1][1] if (i + 1) in gt else None
        r = tr.update(dets[i], im)
        if isinstance(r, tuple):
            r = r[0]
        if r is None:
            r = np.zeros((0, 8), np.float32)
        out[i + 1] = np.asarray(r)
    MASK["mode"], MASK["dets"] = "default", None
    sof = [warp_scalar(H, W, Hh) for H in warps]
    return out, sof


def evaluate(pred, gt):
    """motmetrics summary + per-frame [FP, MISS, SWITCH] counts."""
    import motmetrics as mm
    acc = mm.MOTAccumulator()
    fid_max = max(max(gt), max(pred))
    for fid in range(1, fid_max + 1):
        p = pred.get(fid)
        pids = p[:, 4].astype(int) if p is not None and len(p) else np.zeros(0, int)
        pbox = (p[:, :4].astype(np.float64) if p is not None and len(p)
                else np.zeros((0, 4)))
        gids, gbox = gt.get(fid, (np.zeros(0, int), np.zeros((0, 4))))
        # an empty side needs an explicit (n_gt, n_pred) matrix, not None
        d = (mm.distances.iou_matrix(gbox, pbox, max_iou=IOU_GATE)
             if len(pbox) and len(gbox) else np.empty((len(gids), len(pids))))
        acc.update(gids, pids, d, frameid=fid)
    s = mm.metrics.create().compute(acc, metrics=METRICS, name="x")
    if "mota" not in list(getattr(s, "index", [])):
        s = s.iloc[0]
    res = {k: float(s[k]) for k in METRICS}
    # acc.events is one DataFrame, MultiIndex (FrameId, Event).
    ev_df = acc.events
    types = np.asarray(ev_df["Type"])
    fids = np.asarray(ev_df.index.get_level_values("FrameId"), dtype=int)
    ev = np.zeros((fid_max, 3), dtype=int)
    for col, typ in enumerate(("FP", "MISS", "SWITCH")):
        hit = fids[types == typ]
        if len(hit):
            np.add.at(ev[:, col], hit - 1, 1)
    return res, ev, acc


def process_sequence(job):
    name, out_dir, cache_dir, limit, split, byte, det_thresh = job
    done = Path(out_dir) / f"{name}.json"
    if done.exists() and not limit:            # resume: skip finished seqs
        print(f"[{name}] already done, skip", flush=True)
        with open(done) as f:
            r = json.load(f)
        r.pop("t_det", None), r.pop("t_all", None)
        return r
    cv2.setNumThreads(4)
    TRK.update(byte=byte, det_thresh=det_thresh)
    root = vr(split)
    t0 = time.time()
    paths = sorted(glob.glob(f"{root}/sequences/{name}/*.jpg"))
    if limit:
        paths = paths[:limit]
    gt, n_ign = load_gt(f"{root}/annotations/{name}.txt")
    if len(paths) < 2 or not gt:
        print(f"[{name}] skip ({len(paths)} frames, {len(gt)} gt frames)",
              flush=True)
        return None
    with ThreadPoolExecutor(16) as ex:
        frames = list(ex.map(cv2.imread, paths))
    Hh, W = frames[0].shape[:2]
    sw, sh = DOSE_W, max(1, round(Hh * DOSE_W / W))
    with ThreadPoolExecutor(16) as ex:
        small = list(ex.map(
            lambda im: cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY),
                                  (sw, sh), interpolation=cv2.INTER_AREA
                                  ).astype(np.float32), frames))
    cache = None if limit else Path(cache_dir) / f"{name}.pkl"
    dets = detect_all(frames, cache)
    t_det = time.time() - t0

    install_mask_patch()
    vx, vy, rp = phase_dose(small, W)
    rec = {"rec25": recall_proxy(dets, gt, 0.25),
           "rec60": recall_proxy(dets, gt, 0.6)}
    hs = np.concatenate([b[:, 3] - b[:, 1] for _, b in gt.values()])
    area = np.concatenate([(b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
                           for _, b in gt.values()])
    res = {"seq": name, "split": split, "byte": byte, "det_thresh": det_thresh,
           "n_frames": len(frames), "width": W, "height": Hh,
           "n_gt": int(sum(len(v[0]) for v in gt.values())),
           "n_ignored": n_ign,
           "n_det": int(sum(len(d) for d in dets)),
           "median_gt_h": float(np.median(hs)),
           "gt_area_ratio": float(area.mean() / (W * Hh)),
           "recall": rec, "arms": {},
           "dose": {"vx": np.round(vx, 3).tolist(),
                    "vy": np.round(vy, 3).tolist(),
                    "resp": np.round(rp, 3).tolist()}}
    dump = {}
    for arm in ARMS:
        pred, sof = run_arm(arm, frames, dets, gt)
        m, ev, acc = evaluate(pred, gt)
        chk = (int(ev[:, 0].sum()), int(ev[:, 1].sum()), int(ev[:, 2].sum()))
        ref = (m["num_false_positives"], m["num_misses"],
               m["num_switches"])
        if chk != tuple(int(x) for x in ref):
            print(f"[{name}] {arm} EVENT/METRIC MISMATCH {chk} vs {ref}",
                  flush=True)
        ids = set()
        for p in pred.values():
            if len(p):
                ids.update(p[:, 4].astype(int).tolist())
        ngt = np.zeros(len(frames), dtype=int)
        for fid, (g, _) in gt.items():
            if 1 <= fid <= len(frames):
                ngt[fid - 1] = len(g)
        res["arms"][arm] = {
            "m": m, "n_ids": len(ids),
            "events": [[k + 1, *ev[k].tolist(), int(ngt[k])]
                       for k in range(len(frames))],
            "sof": np.round(np.array(sof), 3).tolist() if sof else []}
        dump[arm] = {"tracks": pred, "acc": acc}
        print(f"[{name}] {arm:6s} MOTA {m['mota']:.4f} IDF1 {m['idf1']:.4f} "
              f"IDSW {int(m['num_switches'])} FP {int(m['num_false_positives'])} "
              f"FN {int(m['num_misses'])} ids {len(ids)}", flush=True)
    with open(Path(out_dir) / f"{name}.json", "w") as f:
        json.dump(res, f)
    with open(Path(out_dir) / f"{name}_tracks.pkl", "wb") as f:
        pickle.dump(dump, f)
    res["t_det"], res["t_all"] = round(t_det, 1), round(time.time() - t0, 1)
    print(f"[{name}] done det {t_det:.0f}s total {time.time() - t0:.0f}s "
          f"rec25 {rec['rec25']:.3f} rec60 {rec['rec60']:.3f} "
          f"median|v| {np.nanmedian(np.hypot(vx, vy)):.2f}px", flush=True)
    return res


def pooled(res, arms):
    """Pooled MOTA from summed event counts + mean MOTA/IDF1 over sequences."""
    out = {}
    for a in arms:
        fp = sum(r["arms"][a]["m"]["num_false_positives"] for r in res)
        fn = sum(r["arms"][a]["m"]["num_misses"] for r in res)
        sw = sum(r["arms"][a]["m"]["num_switches"] for r in res)
        n = sum(r["arms"][a]["m"]["num_objects"] for r in res)
        out[a] = {"mota_pooled": 1 - (fp + fn + sw) / max(1, n),
                  "mota_mean": float(np.mean([r["arms"][a]["m"]["mota"] for r in res])),
                  "idf1_mean": float(np.mean([r["arms"][a]["m"]["idf1"] for r in res])),
                  "motp_mean": float(np.mean([r["arms"][a]["m"]["motp"] for r in res])),
                  "fp": fp, "fn": fn, "sw": sw, "gt": n}
    return out


def paired(res, a, b, key="mota"):
    d = np.array([r["arms"][a]["m"][key] - r["arms"][b]["m"][key]
                  for r in res])
    info = {"mean": float(d.mean()), "median": float(np.median(d)),
            "wins": int((d > 0).sum()), "losses": int((d < 0).sum()),
            "n": len(d)}
    se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
    info["t"] = float(d.mean() / se) if se and se > 0 else float("nan")
    try:
        from scipy.stats import wilcoxon
        if (d != 0).any():
            info["wilcoxon_p"] = float(wilcoxon(d).pvalue)
    except Exception as e:                     # scipy missing: t only
        info["wilcoxon_err"] = str(e)[:80]
    return info


def selftest():
    gt, pa = {}, {}
    for f in range(1, 21):
        boxes = np.array([[10 + 5 * f, 10, 40 + 5 * f, 60],
                          [200 - 3 * f, 100, 230 - 3 * f, 150]], float)
        gt[f] = (np.array([1, 2]), boxes)
        pa[f] = np.concatenate([boxes, [[1], [2]], [[0.9], [0.9]],
                                [[1], [1]], [[0], [0]]], axis=1).astype(np.float32)
    pb = {f: v.copy() for f, v in pa.items()}
    for f in range(11, 21):
        pb[f][0, 4] = 3
    for nm, p in (("perfect", pa), ("switch", pb)):
        m, ev, acc = evaluate(p, gt)
        print(nm, {k: round(m[k], 4) for k in
                   ("mota", "idf1", "num_switches", "num_false_positives",
                    "num_misses", "num_objects")}, "events", ev.sum(0).tolist(),
              "events_container", type(acc.events).__name__)
    frames = [np.random.default_rng(0).integers(0, 255, (108, 192, 3),
                                                dtype=np.uint8) for _ in range(2)]
    gt2 = {1: (np.array([7]), np.array([[10., 10., 50., 60.]]))}
    dets2 = [np.zeros((0, 6)), np.zeros((0, 6))]
    for arm in ARMS:
        install_mask_patch()
        pred, sof = run_arm(arm, frames, dets2, gt2)
        print(arm, "out", pred[2].shape, "warps", len(sof), "mask_mode_after",
              MASK["mode"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--byte", action="store_true",
                    help="OcSort second (BYTE) association pass on")
    ap.add_argument("--det-thresh", type=float, default=None,
                    help="override OcSort det_thresh (default 0.6)")
    ap.add_argument("--only", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    sfx = "" if (args.split == "val" and not args.byte
                 and args.det_thresh is None) else f"_{args.split}"
    if args.byte:
        sfx += "_byte"
    if args.det_thresh is not None:
        sfx += f"_dt{args.det_thresh}"
    args.out_dir = args.out_dir or f"/data/work/e5_v2{sfx}"
    args.cache_dir = args.cache_dir or f"/data/work/e5_cache_{args.split}"
    args.out = args.out or f"/data/work/expE5_v2_results{sfx}.json"
    VR = vr(args.split)
    names = sorted(os.path.basename(p) for p in glob.glob(f"{VR}/sequences/*"))
    if args.only:
        keys = args.only.split(",")
        names = [n for n in names if any(k in n for k in keys)]
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    jobs = [(n, args.out_dir, args.cache_dir, args.limit, args.split,
             args.byte, args.det_thresh) for n in names]
    t0 = time.time()
    with mp.get_context("spawn").Pool(min(args.workers, len(jobs))) as pool:
        res = [r for r in pool.imap_unordered(process_sequence, jobs) if r]
    res.sort(key=lambda r: r["seq"])
    pl = pooled(res, ARMS)
    summary = {"n_seq": len(res), "arms": list(ARMS), "pooled": pl,
               "paired": {f"{a}-{b}": {k: paired(res, a, b, k)
                                       for k in ("mota", "idf1")}
                          for a, b in (("naive", "off"), ("gated", "off"),
                                       ("gated", "naive"), ("oracle", "gated"))},
               "elapsed_s": round(time.time() - t0, 1)}
    print("\n===== PER-SEQUENCE MOTA")
    print("seq".ljust(22) + "".join(a.rjust(10) for a in ARMS))
    for r in res:
        print(r["seq"].ljust(22) + "".join(
            f"{r['arms'][a]['m']['mota']:10.4f}" for a in ARMS))
    print("\n===== POOLED")
    for a in ARMS:
        p = pl[a]
        print(f"{a:7s} MOTA_pooled {p['mota_pooled']:.4f}  MOTA_mean "
              f"{p['mota_mean']:.4f}  IDF1_mean {p['idf1_mean']:.4f}  "
              f"FP {p['fp']} FN {p['fn']} IDSW {p['sw']} GT {p['gt']}")
    print("\n===== PAIRED DIFFERENCES (mean, wins/losses, wilcoxon p)")
    for k, v in summary["paired"].items():
        for mk, s in v.items():
            print(f"{k:13s} {mk:5s} mean {s['mean']:+.4f} median "
                  f"{s['median']:+.4f}  {s['wins']}/{s['losses']}  "
                  f"p={s.get('wilcoxon_p', float('nan')):.3f}")
    with open(args.out, "w") as f:
        json.dump({"summary": summary, "seqs": res}, f)
    print("saved", args.out, f"({len(res)} seqs, {summary['elapsed_s']}s)")


if __name__ == "__main__":
    main()
