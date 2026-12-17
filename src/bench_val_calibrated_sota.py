#!/usr/bin/env python3
"""Zero-leakage validation-calibrated aerial SOTA benchmark on VisDrone2019-MOT.

Off-the-shelf trackers use confidence thresholds (0.50-0.71) tuned on ground-level
MOT17 pedestrians, under-utilizing aerial detectors on small UAV targets.
This script:
  1. Calibrates each tracker's detection/initialization thresholds strictly on
     VisDrone2019-MOT val (7 sequences) using shared YOLO11l (1280 px) detections
     and shared OSNet-x0.25 embeddings across all nine compensable trackers.
  2. Freezes the val-selected configuration and evaluates once on VisDrone2019-MOT
     test-dev (17 sequences) at full frame rate (k=1) and subsampled rates (k=4, 8)
     across No CMC (off), exact-similarity SOF (sof), and frozen UC-CMC
     (uc_fcb with gamma=2 for IoU trackers; uc_fc with gamma=0 for DIoU Hybrid-SORT).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

import bench_data
import bench_eval
import uccmc
from bench_ext_sota import _apply_tt_cmc_shape_preserving, _ensure_tracktrack_importable
from bench_prep import cache_dir, load_dets
from bench_reid import emb_path, load_embs
from bench_track import (
    ID_STRIDE,
    ReplayCMC,
    install_buffer_patch,
    run_tracking,
    uc_arm,
    uc_frame_stats,
)


def run_tt_custom(seq, dets, embs, warps, cmc_mode, fstats, cfg_ov, min_box_area=10.0):
    _ensure_tracktrack_importable()
    import trackers.tracker as tt_tracker
    import trackers.utils as tt_utils

    class Args:
        det_thr = float(cfg_ov.get("det_thr", 0.60))
        init_thr = float(cfg_ov.get("init_thr", 0.70))
        match_thr = float(cfg_ov.get("match_thr", 0.70))
        penalty_p = 0.20
        penalty_q = 0.40
        reduce_step = 0.05
        tai_thr = 0.55
        min_len = 3
        max_time_lost = int(cfg_ov.get("max_time_lost", 60))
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
    frame_state = {"t": 0}

    def custom_apply(tracks, warp_matrix=np.eye(2, 3)):
        if cmc_mode == "off":
            return 0
        if cmc_mode == "sof_native":
            return orig_apply(tracks, warp_matrix)
        st = fstats[frame_state["t"]] if fstats is not None else None
        _apply_tt_cmc_shape_preserving(tracks, warp_matrix, fstat=st, cov_on=cov_on)
        return 0

    tt_tracker.apply_cmc = custom_apply
    try:
        rows = []
        for ci, c in enumerate(seq.classes):
            tr = tt_tracker.Tracker(Args(), seq.name)
            idx_holder = [0]

            def _get_warp():
                i = idx_holder[0]
                idx_holder[0] += 1
                if warps is None or i >= len(warps):
                    return np.eye(2, 3, dtype=np.float64)
                return warps[i, :2, :3].astype(np.float64).copy()

            tr.cmc.get_warp_matrix = _get_warp
            for t in range(seq.T):
                frame_state["t"] = t
                uccmc.STATE["stats"] = fstats[t] if fstats is not None else None
                d = dets[t].astype(np.float64)
                sel = (d[:, 5] == c) & (d[:, 2] > d[:, 0]) & (d[:, 3] > d[:, 1])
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


def run_boxmot_extra_custom(tracker_name, cmc, seq, dets, embs, warps, fstats, cfg_ov):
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
        kw.update(cfg_ov)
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
        valid = (d[:, 2] > d[:, 0]) & (d[:, 3] > d[:, 1])
        for ci, c in enumerate(seq.classes):
            sel = valid & (d[:, 5] == c)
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


def eval_seq_job(job):
    split, det_tag, reid_tag, tracker, use_reid, cmc, cfg_ov, seq_name = job
    seq = [s for s in bench_data.load("visdrone", split) if s.name == seq_name][0]
    root = cache_dir("visdrone", split)
    dets = load_dets(root / "det" / det_tag / f"{seq_name}.npz")
    embs = load_embs(emb_path("visdrone", split, det_tag, reid_tag, seq_name), dets) if use_reid else None
    uc = uc_arm(cmc) if cmc not in ("off", "sof", "sof_native", "pc") else None
    warp_name = None if cmc == "off" else ("sof" if cmc == "sof_native" else (cmc if uc is None else uc["warp_arm"]))
    warps = None if warp_name is None else np.load(root / "cmc" / det_tag / warp_name / f"{seq_name}.npy")
    fstats = None if uc is None else uc_frame_stats("visdrone", split, det_tag, seq, uc)

    if tracker == "tracktrack":
        pred = run_tt_custom(seq, dets, embs, warps, cmc, fstats, cfg_ov)
    elif tracker in ("strongsort", "occluboost"):
        pred = run_boxmot_extra_custom(tracker, cmc, seq, dets, embs, warps, fstats, cfg_ov)
    else:
        pred = run_tracking(tracker, cmc, seq, dets, warps, cfg_ov, False, embs=embs, fstats=fstats)

    ev = bench_eval.eval_sequence(seq.gt, seq.ign, pred[:, :7], seq.T, seq.W,
                                  seq.H, seq.classes, ign_rule=seq.ign_rule)
    return seq_name, ev


def eval_arm(ex, split, det_tag, reid_tag, tracker, use_reid, cmc, cfg_ov):
    seqs = [s.name for s in bench_data.load("visdrone", split)]
    jobs = [(split, det_tag, reid_tag, tracker, use_reid, cmc, cfg_ov, n) for n in seqs]
    per = dict(ex.map(eval_seq_job, jobs))
    det = bench_eval.summary(bench_eval.combine(per, "det"))
    per_seq = {n: bench_eval.summary(bench_eval.combine({n: r}, "det")) for n, r in per.items()}
    return {"det": det, "per_seq": per_seq}


def paired_stats(sA, sB):
    seqs = sorted(set(sA["per_seq"]) & set(sB["per_seq"]))
    g = np.array([100.0 * (sA["per_seq"][q]["HOTA"] - sB["per_seq"][q]["HOTA"]) for q in seqs])
    nz = g[np.abs(g) > 1e-9]
    p = float(wilcoxon(nz).pvalue) if len(nz) >= 2 else 1.0
    return {
        "dHOTA_det": float(100.0 * (sA["det"]["HOTA"] - sB["det"]["HOTA"])),
        "dHOTA_seq_mean": float(g.mean()),
        "n_pos": int((g > 1e-9).sum()),
        "n": len(g),
        "p": p,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det-tag", default="v11l_1280")
    ap.add_argument("--reid-tag", default="osnet025")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--merge-existing", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    specs = [
        ("bytetrack", False, "uc_fcb", [
            {"track_thresh": tt, "match_thresh": mt}
            for tt in (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60) for mt in (0.85, 0.90)
        ]),
        ("ocsort", False, "uc_fcb", [
            {"det_thresh": dt, "iou_threshold": it}
            for dt in (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60) for it in (0.20, 0.30)
        ]),
        ("botsort_reid", True, "uc_fcb", [
            {"track_high_thresh": th, "new_track_thresh": nt, "det_thresh": round(min(0.25, th - 0.05), 4)}
            for th, nt in (
                (0.20, 0.25), (0.25, 0.30), (0.30, 0.35),
                (0.35, 0.40), (0.40, 0.45), (0.45, 0.50), (0.50, 0.55), (0.6297, 0.6246),
            )
        ]),
        ("deepocsort_reid", True, "uc_fcb", [
            {"det_thresh": dt, "iou_threshold": it}
            for dt in (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50) for it in (0.20, 0.30)
        ]),
        ("hybridsort_reid", True, "uc_fc", [
            {"det_thresh": dt, "track_thresh": tt}
            for dt, tt in (
                (0.15, 0.15), (0.20, 0.20),
                (0.25, 0.25), (0.30, 0.28), (0.35, 0.30), (0.3863, 0.3191), (0.45, 0.35),
            )
        ]),
        ("boosttrack_reid", True, "uc_fcb", [
            {"det_thresh": dt, "iou_threshold": it}
            for dt in (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60) for it in (0.20, 0.30)
        ]),
        ("strongsort", True, "uc_fcb", [
            {"min_conf": mc, "max_iou_dist": mid}
            for mc in (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60) for mid in (0.70, 0.80)
        ]),
        ("occluboost", True, "uc_fcb", [
            {"det_thresh": dt, "new_track_thresh": nt, "instant_confirm_thresh": ic}
            for dt, nt, ic in (
                (0.25, 0.35, 0.35),
                (0.30, 0.40, 0.40),
                (0.35, 0.45, 0.45),
                (0.40, 0.50, 0.50),
                (0.45, 0.55, 0.55),
                (0.50, 0.60, 0.60),
                (0.5678626013369781, 0.7128242784621849, 0.6783889178413256),
            )
        ]),
        ("tracktrack", True, "uc_fcb", [
            {"det_thr": dt, "init_thr": it, "match_thr": mt}
            for dt, it in (
                (0.20, 0.30), (0.25, 0.30), (0.25, 0.35), (0.30, 0.35),
                (0.30, 0.40), (0.35, 0.45), (0.40, 0.50), (0.45, 0.55), (0.50, 0.60), (0.60, 0.70),
            )
            for mt in (0.70, 0.75)
        ]),
    ]

    t0 = time.time()
    out_path = Path(a.out)
    if a.merge_existing and out_path.exists():
        out_report = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        out_report = {"protocol": "VisDrone val calibration -> frozen test-dev evaluation", "trackers": {}}

    with ProcessPoolExecutor(a.workers) as ex:
        for label, use_reid, uc_mode, grid in specs:
            if a.merge_existing and label in out_report["trackers"]:
                print(f"[SKIP cached] {label}", flush=True)
                continue
            base_tr = label.replace("_reid", "")
            print(f"\n=== Calibrating {label} on VisDrone val ({len(grid)} configs) ===", flush=True)
            best_sof = (-1.0, None, None)
            best_off = (-1.0, None, None)
            for cfg in grid:
                r_sof = eval_arm(ex, "val", a.det_tag, a.reid_tag, base_tr, use_reid, "sof", cfg)
                r_off = eval_arm(ex, "val", a.det_tag, a.reid_tag, base_tr, use_reid, "off", cfg)
                hs, ho = r_sof["det"]["HOTA"], r_off["det"]["HOTA"]
                if hs > best_sof[0]:
                    best_sof = (hs, cfg, r_sof)
                if ho > best_off[0]:
                    best_off = (ho, cfg, r_off)
                print(f"  val cfg={cfg} -> off {100*ho:.2f} | sof {100*hs:.2f}", flush=True)

            cfg_star = best_sof[1]
            cfg_off_star = best_off[1]
            print(f"  [SELECTED on val] {label}: sof_cfg={cfg_star} (val HOTA {100*best_sof[0]:.2f}), "
                  f"off_cfg={cfg_off_star} (val HOTA {100*best_off[0]:.2f})", flush=True)

            tr_res = {
                "val_selected_sof_cfg": cfg_star,
                "val_selected_off_cfg": cfg_off_star,
                "val_best_sof_HOTA": best_sof[0],
                "val_best_off_HOTA": best_off[0],
                "uc_mode": uc_mode,
                "strides": {},
            }
            for stride, sp_name in ((1, "test-dev"), (4, "test-dev_s4"), (8, "test-dev_s8")):
                arms_to_run = ["off", "sof", uc_mode]
                if base_tr == "tracktrack" and stride == 1:
                    arms_to_run = ["off", "sof_native", "sof", uc_mode]
                s_res = {}
                for arm in arms_to_run:
                    s_res[arm] = eval_arm(ex, sp_name, a.det_tag, a.reid_tag, base_tr, use_reid, arm, cfg_star)
                if stride == 1 and cfg_off_star != cfg_star:
                    s_res["off_tuned_separately"] = eval_arm(
                        ex, sp_name, a.det_tag, a.reid_tag, base_tr, use_reid, "off", cfg_off_star
                    )
                summary_stride = {arm: s_res[arm]["det"] for arm in s_res}
                summary_stride["sof_vs_off"] = paired_stats(s_res["sof"], s_res["off"])
                summary_stride["uc_vs_off"] = paired_stats(s_res[uc_mode], s_res["off"])
                summary_stride["uc_vs_sof"] = paired_stats(s_res[uc_mode], s_res["sof"])
                if "off_tuned_separately" in s_res:
                    summary_stride["sof_vs_sep_off"] = paired_stats(s_res["sof"], s_res["off_tuned_separately"])
                tr_res["strides"][f"k{stride}"] = summary_stride

                d_off = s_res["off"]["det"]
                d_sof = s_res["sof"]["det"]
                d_uc = s_res[uc_mode]["det"]
                p_uc_sof = summary_stride["uc_vs_sof"]
                print(f"  [test-dev k={stride}] {label}: off {100*d_off['HOTA']:.2f} "
                      f"-> sof {100*d_sof['HOTA']:.2f} (MOTA {100*d_sof['MOTA']:.2f}, IDF1 {100*d_sof['IDF1']:.2f}, IDSW {d_sof['IDSW']}) "
                      f"-> {uc_mode} {100*d_uc['HOTA']:.2f} (seq dHOTA vs sof {p_uc_sof['dHOTA_seq_mean']:+.2f}, "
                      f"{p_uc_sof['n_pos']}/{p_uc_sof['n']}, p={p_uc_sof['p']:.4f})", flush=True)

            out_report["trackers"][label] = tr_res
            out_path.write_text(json.dumps(out_report, indent=1), encoding="utf-8")

    ordered = {}
    for label, *_ in specs:
        if label in out_report["trackers"]:
            ordered[label] = out_report["trackers"][label]
    out_report["trackers"] = ordered
    out_path.write_text(json.dumps(out_report, indent=1), encoding="utf-8")
    print(f"\nVAL_CALIBRATED_SOTA_DONE in {time.time()-t0:.1f}s -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
