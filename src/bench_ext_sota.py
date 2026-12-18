#!/usr/bin/env python3
"""Unified-detector SOTA expansion on VisDrone2019-MOT:
1. StrongSORT (BoxMOT 26.0.0) + OSNet-x0.25: off, sof, pc, uc_fcb (k=2)
2. OccluBoost (BoxMOT 26.0.0) + OSNet-x0.25: off, sof, pc, uc_fcb (k=2)
3. TrackTrack (Shim et al., CVPR 2025; official code from DynUAV repo) +
   shared YOLO11l detections + shared OSNet-x0.25 embeddings:
   - off (no CMC)
   - sof_native (TrackTrack's native kron(I_4, R) update on SOF warps)
   - sof (shape-preserving similarity update on SOF warps)
   - pc (phase-correlation 2-DOF translation)
   - uc_fcb (shape-preserving SOF + Prop. 4 covariance & gate, k=2)

All methods read the exact same v11l_1280 detection cache and osnet025
embedding cache, run per evaluated class, and are scored with bench_eval.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import pickle
import sys
import time
import types
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

import bench_data
import bench_eval
import uccmc
from bench_prep import cache_dir, load_dets
from bench_reid import emb_path, load_embs
from bench_track import (
    ID_STRIDE,
    ReplayCMC,
    combine_arm,
    install_buffer_patch,
    uc_arm,
    uc_frame_stats,
    write_mot,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent
TT_ROOT = Path(
    os.environ.get(
        "TRACKTRACK_ROOT",
        str(_REPO_ROOT / "TrackTrack")
        if (_REPO_ROOT / "TrackTrack").exists()
        else "/tmp/ext_sota/tracktrack",
    )
)


def _ensure_tracktrack_importable():
    if "lap" not in sys.modules:
        sys.modules["lap"] = types.ModuleType("lap")
    if "trackers" not in sys.modules:
        pkg = types.ModuleType("trackers")
        pkg.__path__ = [str(TT_ROOT)]
        sys.modules["trackers"] = pkg
    if str(TT_ROOT) not in sys.path:
        sys.path.insert(0, str(TT_ROOT))


def _apply_tt_cmc_shape_preserving(tracks, W23, fstat=None, cov_on=False):
    """Shape-preserving similarity state update for TrackTrack's
    [cx, cy, w, h, vx, vy, vw, vh] Kalman state, plus optional Prop. 4
    position covariance injection."""
    if not tracks:
        return
    A = np.asarray(W23[:, :2], np.float64)
    b = np.asarray(W23[:, 2], np.float64)
    det = float(np.linalg.det(A))
    scale = np.sqrt(max(det, 1e-12))
    J = np.zeros((8, 8), np.float64)
    J[:2, :2] = A
    J[2, 2] = scale
    J[3, 3] = scale
    J[4:6, 4:6] = A
    J[6, 6] = scale
    J[7, 7] = scale
    centres = np.array([t.mean[:2] for t in tracks], np.float64)
    extra_v = (uccmc.position_var(centres, fstat)
               if (cov_on and fstat is not None) else None)
    for i, t in enumerate(tracks):
        m = J @ t.mean
        m[:2] += b
        P = J @ t.covariance @ J.T
        if extra_v is not None:
            P[0, 0] += extra_v[i]
            P[1, 1] += extra_v[i]
        t.mean = m
        t.covariance = P


def run_tracktrack_seq(seq, dets, embs, warps, cmc_mode, fstats=None,
                       min_box_area=10.0):
    _ensure_tracktrack_importable()
    import trackers.tracker as tt_tracker
    import trackers.utils as tt_utils

    class Args:
        det_thr = 0.60
        init_thr = 0.70
        match_thr = 0.70
        penalty_p = 0.20
        penalty_q = 0.40
        reduce_step = 0.05
        tai_thr = 0.55
        min_len = 3
        max_time_lost = 60
        data_path = "VisDrone"

    orig_iou_distance = tt_utils.iou_distance
    uc = uc_arm(cmc_mode) if cmc_mode not in ("off", "sof_native", "sof", "pc") else None
    k_gate = uc["k"] if uc is not None else 0.0
    cov_on = uc["cov"] if uc is not None else False

    def patched_iou_distance(a_tracks, b_tracks):
        if k_gate > 0.0 and uccmc.STATE["stats"] is not None and len(a_tracks) and len(b_tracks):
            ab = uccmc.grow_uncertain(
                np.ascontiguousarray([t.x1y1x2y2 for t in a_tracks], np.float64), k_gate)
            bb = uccmc.grow_uncertain(
                np.ascontiguousarray([t.x1y1x2y2 for t in b_tracks], np.float64), k_gate)
            h_iou = (np.minimum(ab[:, 3:4], bb[:, 3:4].T) - np.maximum(ab[:, 1:2], bb[:, 1:2].T))
            h_iou /= np.maximum(1e-6, (np.maximum(ab[:, 3:4], bb[:, 3:4].T) - np.minimum(ab[:, 1:2], bb[:, 1:2].T)))
            iou_sim = tt_utils.bbox_overlaps(ab, bb)
            return iou_sim, 1.0 - h_iou * iou_sim
        return orig_iou_distance(a_tracks, b_tracks)

    tt_utils.iou_distance = patched_iou_distance
    tt_tracker.iou_distance = patched_iou_distance

    orig_apply = tt_tracker.apply_cmc
    frame_State = {"t": 0}

    def custom_apply(tracks, warp_matrix=np.eye(2, 3)):
        if cmc_mode == "off":
            return 0
        if cmc_mode == "sof_native":
            return orig_apply(tracks, warp_matrix)
        st = fstats[frame_State["t"]] if fstats is not None else None
        _apply_tt_cmc_shape_preserving(tracks, warp_matrix, fstat=st, cov_on=cov_on)
        return 0

    tt_tracker.apply_cmc = custom_apply
    try:
        rows = []
        for ci, c in enumerate(seq.classes):
            tr = tt_tracker.Tracker(Args(), seq.name)
            # Replace CMC file reader with direct warp array replay
            idx_holder = [0]

            def _get_warp():
                i = idx_holder[0]
                idx_holder[0] += 1
                if warps is None or i >= len(warps):
                    return np.eye(2, 3, dtype=np.float64)
                return warps[i, :2, :3].astype(np.float64).copy()

            tr.cmc.get_warp_matrix = _get_warp
            for t in range(seq.T):
                frame_State["t"] = t
                uccmc.STATE["stats"] = fstats[t] if fstats is not None else None
                d = dets[t].astype(np.float64)
                sel = d[:, 5] == c
                dc = d[sel]
                ec = embs[t][sel].astype(np.float64)
                if len(dc):
                    packed = np.concatenate([dc, ec], axis=1)
                    res = tr.update(packed, packed)
                else:
                    res = tr.update_without_detections()
                for tobj in res:
                    x1, y1, w, h = tobj.x1y1wh
                    if tobj.track_id > 0 and w * h > min_box_area:
                        rows.append([t, tobj.track_id + ci * ID_STRIDE,
                                     x1, y1, x1 + w, y1 + h, c, tobj.score])
        uccmc.STATE["stats"] = None
        return np.array(rows, np.float64) if rows else np.zeros((0, 8))
    finally:
        tt_utils.iou_distance = orig_iou_distance
        tt_tracker.iou_distance = orig_iou_distance
        tt_tracker.apply_cmc = orig_apply


def run_boxmot_extra_seq(tracker_name, cmc, seq, dets, embs, warps, fstats):
    install_buffer_patch()
    uc = uc_arm(cmc)
    if uc is not None:
        uccmc.install_state_patch()
    uccmc.STATE.update(stats=None, cov=False, k=0.0)

    if tracker_name == "strongsort":
        from boxmot.trackers.strongsort.config import StrongSortConfig
        from boxmot.trackers.strongsort.tracker import StrongSort
        Cls, Cfg = StrongSort, StrongSortConfig
    elif tracker_name == "occluboost":
        from boxmot.trackers.occluboost.config import OccluBoostConfig
        from boxmot.trackers.occluboost.tracker import OccluBoost
        Cls, Cfg = OccluBoost, OccluBoostConfig
    else:
        raise ValueError(tracker_name)

    feed = {"e": None, "calls": 0}

    def resolver(*, geometry, **kw):
        e = feed["e"]
        if e is None or len(e) != len(geometry):
            raise RuntimeError("embedding rows out of sync")
        feed["calls"] += 1
        return e

    trk = {}
    for c in seq.classes:
        base = Cfg()
        kw = {"use_cmc": cmc != "off"}
        if hasattr(base, "use_embeddings"):
            kw["use_embeddings"] = True
        cfg = dataclasses.replace(base, **kw)
        tr = Cls(config=cfg, reid=None)
        tr._resolve_input_embeddings = resolver
        if cmc != "off":
            tr.cmc = (ReplayCMC(warps) if uc is None else
                      uccmc.ReplayUC(warps, fstats, uc["cov"], uc["k"]))
        trk[c] = tr

    dummy = np.zeros((seq.H, seq.W, 3), np.uint8)
    rows = []
    for t in range(seq.T):
        d = dets[t].astype(np.float64)
        for ci, c in enumerate(seq.classes):
            sel = d[:, 5] == c
            dc = d[sel]
            feed["e"] = np.ascontiguousarray(embs[t][sel], np.float32)
            r = trk[c].update(np.ascontiguousarray(dc), dummy)
            if isinstance(r, tuple):
                r = r[0]
            if r is None or not len(r):
                continue
            r = np.asarray(r, np.float64)
            rows.append(np.stack([np.full(len(r), t), r[:, 4] + ci * ID_STRIDE,
                                  r[:, 0], r[:, 1], r[:, 2], r[:, 3],
                                  np.full(len(r), c), r[:, 5]], 1))
    uccmc.STATE.update(stats=None, cov=False, k=0.0)
    return np.concatenate(rows, 0) if rows else np.zeros((0, 8))


def process_job(job):
    dataset, split, det_tag, reid_tag, tracker, cmc, out_dir, min_area, name = job
    suffix = "_k2" if cmc == "uc_fcb" else ""
    arm_dir = Path(out_dir) / f"{tracker}__{cmc}{suffix}"
    pk = arm_dir / f"{name}.pkl"
    if pk.exists():
        return name, tracker, cmc, "cached"
    t0 = time.time()
    seq = [s for s in bench_data.load(dataset, split) if s.name == name][0]
    root = cache_dir(dataset, split)
    dets = load_dets(root / "det" / det_tag / f"{name}.npz")
    embs = load_embs(emb_path(dataset, split, det_tag, reid_tag, name), dets)
    uc = uc_arm(cmc)
    warp_name = None if cmc == "off" else ("sof" if cmc == "sof_native" else (cmc if uc is None else uc["warp_arm"]))
    warps = None if warp_name is None else np.load(root / "cmc" / det_tag / warp_name / f"{name}.npy")
    fstats = None if uc is None else uc_frame_stats(dataset, split, det_tag, seq, uc)

    if tracker == "tracktrack":
        pred = run_tracktrack_seq(seq, dets, embs, warps, cmc, fstats=fstats,
                                  min_box_area=min_area)
    else:
        pred = run_boxmot_extra_seq(tracker, cmc, seq, dets, embs, warps, fstats)

    arm_dir.mkdir(parents=True, exist_ok=True)
    write_mot(arm_dir / f"{name}.txt", pred)
    p7 = pred[:, :7]
    res = {"cw": bench_eval.eval_sequence(seq.gt, seq.ign, p7, seq.T, seq.W,
                                          seq.H, seq.classes, ign_rule=seq.ign_rule),
           "ca": bench_eval.eval_sequence(seq.gt, seq.ign, p7, seq.T, seq.W,
                                          seq.H, seq.classes, class_agnostic=True,
                                          ign_rule=seq.ign_rule)}
    with open(pk, "wb") as f:
        pickle.dump(res, f)
    return name, tracker, cmc + suffix, f"{time.time()-t0:.1f}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test-dev")
    ap.add_argument("--det-tag", default="v11l_1280")
    ap.add_argument("--reid-tag", default="osnet025")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--tt-min-area", type=float, default=10.0)
    a = ap.parse_args()

    seqs = [s.name for s in bench_data.load("visdrone", a.split)]
    plan = [
        ("strongsort", ["off", "sof", "pc", "uc_fcb"]),
        ("occluboost", ["off", "sof", "pc", "uc_fcb"]),
        ("tracktrack", ["off", "sof_native", "sof", "pc", "uc_fcb"]),
    ]
    jobs = [("visdrone", a.split, a.det_tag, a.reid_tag, tr, cm, a.out,
             a.tt_min_area, n)
            for tr, cms in plan for cm in cms for n in seqs]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for name, tr, cm, msg in ex.map(process_job, jobs):
            print(f"[{tr}/{cm}/{name}] {msg}", flush=True)

    report = {}
    for tr, cms in plan:
        report[tr] = {}
        for cm in cms:
            arm_key = cm + ("_k2" if cm == "uc_fcb" else "")
            s = combine_arm(Path(a.out) / f"{tr}__{arm_key}", seqs)["cw"]
            report[tr][arm_key] = s
        ref = report[tr]["off"]
        print(f"\n=== {tr} ({a.split}) ===")
        for arm_key, s in report[tr].items():
            d = s["det"]
            msg = ""
            if arm_key != "off":
                g = np.array([100 * (s["per_seq"][q]["HOTA"] - ref["per_seq"][q]["HOTA"])
                              for q in seqs])
                p = float(wilcoxon(g[np.abs(g) > 1e-9]).pvalue)
                msg = (f" | vs off: dHOTA_det={100*(d['HOTA']-ref['det']['HOTA']):+.2f}, "
                       f"seq_mean={g.mean():+.2f} ({int((g>0).sum())}/{len(g)}, p={p:.4f})")
            print(f"  {arm_key:12s} HOTA {100*d['HOTA']:.2f} DetA {100*d['DetA']:.2f} "
                  f"AssA {100*d['AssA']:.2f} MOTA {100*d['MOTA']:.2f} "
                  f"IDF1 {100*d['IDF1']:.2f} IDSW {d['IDSW']:5d}{msg}", flush=True)

    summary_out = {tr: {k: {"det": v["det"], "per_seq": v["per_seq"]}
                        for k, v in arms.items()}
                   for tr, arms in report.items()}
    (Path(a.out) / "ext_sota_report.json").write_text(json.dumps(summary_out, indent=1))
    print(f"EXT_SOTA_DONE {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
