#!/usr/bin/env python3
"""Controls for alternative explanations of the CMC gain:
1. Kalman process-noise inflation (constant Q-scaling s in {1, 2, 4, 9, 16}
   and causal dose-adaptive Q_t = (1 + c * d_t^2) * Q_0) without and with CMC.
2. Per-tracker hyperparameter tuning on VisDrone val (separately for no-CMC
   and CMC), evaluated frozen on VisDrone test-dev.

Uses the shared v11l_1280 detection and warp caches and bench_eval rules.
"""
from __future__ import annotations

import argparse
import dataclasses
import importlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

import bench_data
import bench_eval
from bench_prep import cache_dir, load_dets
from bench_track import ID_STRIDE, ReplayCMC

DOSE_Q = {"active": False, "scale": 1.0}


def install_dose_q_patch():
    from boxmot.trackers.common.motion.kalman_filters import base as kfb
    B = kfb.BaseKalmanFilter
    if getattr(B._elapsed_motion, "_dose_q", False):
        return
    orig = B._elapsed_motion

    def patched(self, noise, dt, *args, **kw):
        F, Q = orig(self, noise, dt, *args, **kw)
        if DOSE_Q["active"] and DOSE_Q["scale"] != 1.0:
            Q = Q * float(DOSE_Q["scale"])
        return F, Q

    patched._dose_q = True
    B._elapsed_motion = patched


def build_tracker(name, cmc_on, q_scale=1.0, overrides=None):
    from boxmot.trackers.common.motion.kalman_filters.config import (
        KalmanConfig, KalmanNoiseConfig)
    overrides = overrides or {}
    table = {"bytetrack": ("ByteTrack", "ByteTrackConfig"),
             "ocsort": ("OcSort", "OcSortConfig"),
             "botsort": ("BotSort", "BotSortConfig"),
             "deepocsort": ("DeepOcSort", "DeepOcSortConfig"),
             "hybridsort": ("HybridSort", "HybridSortConfig"),
             "boosttrack": ("BoostTrack", "BoostTrackConfig")}
    tn, cn = table[name]
    tm = importlib.import_module(f"boxmot.trackers.{name}.tracker")
    cm = importlib.import_module(f"boxmot.trackers.{name}.config")
    base = getattr(cm, cn)()
    kw = {"use_cmc": bool(cmc_on)}
    if hasattr(base, "use_embeddings"):
        kw["use_embeddings"] = False
    kw.update(overrides)
    cfg = dataclasses.replace(base, **kw)
    kcfg = KalmanConfig(noise=KalmanNoiseConfig(
        process_position_scale=float(q_scale),
        process_velocity_scale=float(q_scale)))
    T = getattr(tm, tn)
    try:
        return T(config=cfg, kalman=kcfg, reid=None)
    except TypeError:
        return T(config=cfg, kalman=kcfg)


def run_one_seq(job):
    dataset, split, det_tag, tracker, cmc, q_mode, q_param, overrides, name = job
    install_dose_q_patch()
    seq = [s for s in bench_data.load(dataset, split) if s.name == name][0]
    root = cache_dir(dataset, split)
    dets = load_dets(root / "det" / det_tag / f"{name}.npz")
    warps = (None if cmc == "off" else
             np.load(root / "cmc" / det_tag / cmc / f"{name}.npy"))
    z = np.load(root / "dose" / f"{name}.npz")
    dose = np.nan_to_num(np.hypot(z["vx"], z["vy"]), nan=0.0)
    q_const = float(q_param) if q_mode == "const" else 1.0
    trk = {}
    for c in seq.classes:
        tr = build_tracker(tracker, cmc != "off", q_scale=q_const,
                           overrides=overrides)
        if cmc != "off":
            tr.cmc = ReplayCMC(warps)
        trk[c] = tr
    dummy = np.zeros((seq.H, seq.W, 3), np.uint8)
    rows = []
    for t in range(seq.T):
        if q_mode == "dose":
            DOSE_Q["active"] = True
            # scale Q_t = 1 + c * (d_t / 5 px)^2, capped at 25
            DOSE_Q["scale"] = min(25.0, 1.0 + float(q_param) * (dose[t] / 5.0) ** 2)
        else:
            DOSE_Q["active"] = False
            DOSE_Q["scale"] = 1.0
        d = dets[t].astype(np.float64)
        for ci, c in enumerate(seq.classes):
            dc = d[d[:, 5] == c]
            r = trk[c].update(np.ascontiguousarray(dc), dummy)
            if isinstance(r, tuple):
                r = r[0]
            if r is None or not len(r):
                continue
            r = np.asarray(r, np.float64)
            rows.append(np.stack([np.full(len(r), t), r[:, 4] + ci * ID_STRIDE,
                                  r[:, 0], r[:, 1], r[:, 2], r[:, 3],
                                  np.full(len(r), c), r[:, 5]], 1))
    DOSE_Q["active"] = False
    DOSE_Q["scale"] = 1.0
    pred = np.concatenate(rows, 0) if rows else np.zeros((0, 8))
    ev = bench_eval.eval_sequence(seq.gt, seq.ign, pred[:, :7], seq.T, seq.W,
                                  seq.H, seq.classes, ign_rule=seq.ign_rule)
    return name, ev


def eval_config(dataset, split, det_tag, tracker, cmc, q_mode="const",
                q_param=1.0, overrides=None, workers=10):
    seqs = [s.name for s in bench_data.load(dataset, split)]
    jobs = [(dataset, split, det_tag, tracker, cmc, q_mode, q_param,
             overrides or {}, n) for n in seqs]
    per = {}
    with ProcessPoolExecutor(workers) as ex:
        for name, ev in ex.map(run_one_seq, jobs):
            per[name] = ev
    det = bench_eval.summary(bench_eval.combine(per, "det"))
    per_seq = {n: bench_eval.summary(bench_eval.combine({n: r}, "det"))
               for n, r in per.items()}
    return {"det": det, "per_seq": per_seq}


def paired_diff(sA, sR):
    seqs = sorted(set(sA["per_seq"]) & set(sR["per_seq"]))
    g = np.array([100 * (sA["per_seq"][q]["HOTA"] - sR["per_seq"][q]["HOTA"])
                  for q in seqs])
    nz = g[np.abs(g) > 1e-9]
    p = float(wilcoxon(nz).pvalue) if len(nz) >= 2 else 1.0
    return {"dHOTA_det": 100 * (sA["det"]["HOTA"] - sR["det"]["HOTA"]),
            "dHOTA_seq_mean": float(g.mean()),
            "n_pos": int((g > 0).sum()), "n": len(g), "p": p}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det-tag", default="v11l_1280")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    report = {"q_scaling": {}, "tuning_control": {}}

    # 1. Q-scaling study: select best Q on val, then evaluate full grid on test-dev
    for tr in ("bytetrack", "ocsort"):
        report["q_scaling"][tr] = {"val": {}, "test-dev": {}}
        for sp in ("val", "test-dev"):
            ref_off = eval_config("visdrone", sp, a.det_tag, tr, "off",
                                  "const", 1.0, workers=a.workers)
            ref_sof = eval_config("visdrone", sp, a.det_tag, tr, "sof",
                                  "const", 1.0, workers=a.workers)
            cur = {"off_q1": ref_off, "sof_q1": ref_sof}
            for qs in (2.0, 4.0, 9.0, 16.0):
                cur[f"off_q{int(qs)}"] = eval_config(
                    "visdrone", sp, a.det_tag, tr, "off", "const", qs,
                    workers=a.workers)
            for dc in (1.0, 4.0):
                cur[f"off_doseq{int(dc)}"] = eval_config(
                    "visdrone", sp, a.det_tag, tr, "off", "dose", dc,
                    workers=a.workers)
            summ = {}
            for k, v in cur.items():
                d = v["det"]
                row = {m: d[m] for m in ("HOTA", "DetA", "AssA", "MOTA", "IDF1", "IDSW")}
                if k != "off_q1":
                    row["vs_off_q1"] = paired_diff(v, ref_off)
                if k != "sof_q1":
                    row["vs_sof_q1"] = paired_diff(v, ref_sof)
                summ[k] = row
                print(f"[Q/{sp}] {tr:10s} {k:12s} HOTA {100*d['HOTA']:.2f} "
                      f"AssA {100*d['AssA']:.2f} IDSW {d['IDSW']}", flush=True)
            report["q_scaling"][tr][sp] = summ

    # 2. Hyperparameter tuning fairness control on VisDrone val -> frozen test-dev
    grids = {
        "bytetrack": [
            {"track_thresh": tt, "match_thresh": mt, "max_age": ma}
            for tt in (0.45, 0.60) for mt in (0.80, 0.90) for ma in (30, 60)
        ],
        "ocsort": [
            {"det_thresh": dt, "iou_threshold": it, "max_age": ma}
            for dt in (0.45, 0.60) for it in (0.20, 0.30) for ma in (30, 60)
        ],
    }
    for tr, grid in grids.items():
        val_off, val_sof = [], []
        for cfg in grid:
            ro = eval_config("visdrone", "val", a.det_tag, tr, "off", "const",
                             1.0, overrides=cfg, workers=a.workers)
            rs = eval_config("visdrone", "val", a.det_tag, tr, "sof", "const",
                             1.0, overrides=cfg, workers=a.workers)
            val_off.append((ro["det"]["HOTA"], cfg, ro["det"]))
            val_sof.append((rs["det"]["HOTA"], cfg, rs["det"]))
        best_off_cfg = max(val_off, key=lambda x: x[0])[1]
        best_sof_cfg = max(val_sof, key=lambda x: x[0])[1]
        print(f"[Tune/val] {tr} best off cfg: {best_off_cfg}, best sof cfg: {best_sof_cfg}", flush=True)
        td_def_off = eval_config("visdrone", "test-dev", a.det_tag, tr, "off", workers=a.workers)
        td_def_sof = eval_config("visdrone", "test-dev", a.det_tag, tr, "sof", workers=a.workers)
        td_tun_off = eval_config("visdrone", "test-dev", a.det_tag, tr, "off",
                                 overrides=best_off_cfg, workers=a.workers)
        td_tun_sof = eval_config("visdrone", "test-dev", a.det_tag, tr, "sof",
                                 overrides=best_sof_cfg, workers=a.workers)
        # Also paired at the same tuned-off config so only CMC changes
        td_tun_off_plus_cmc = eval_config("visdrone", "test-dev", a.det_tag, tr, "sof",
                                          overrides=best_off_cfg, workers=a.workers)
        report["tuning_control"][tr] = {
            "best_val_off_cfg": best_off_cfg,
            "best_val_sof_cfg": best_sof_cfg,
            "val_best_off_HOTA": float(max(val_off, key=lambda x: x[0])[0]),
            "val_best_sof_HOTA": float(max(val_sof, key=lambda x: x[0])[0]),
            "testdev_default_off": td_def_off["det"],
            "testdev_default_sof": td_def_sof["det"],
            "testdev_tuned_off": td_tun_off["det"],
            "testdev_tuned_sof": td_tun_sof["det"],
            "testdev_tuned_off_with_cmc": td_tun_off_plus_cmc["det"],
            "gain_default": paired_diff(td_def_sof, td_def_off),
            "gain_separately_tuned": paired_diff(td_tun_sof, td_tun_off),
            "gain_at_tuned_off_cfg": paired_diff(td_tun_off_plus_cmc, td_tun_off),
        }
        print(f"[Tune/td] {tr}: default {100*td_def_off['det']['HOTA']:.2f}->{100*td_def_sof['det']['HOTA']:.2f} "
              f"| separately tuned {100*td_tun_off['det']['HOTA']:.2f}->{100*td_tun_sof['det']['HOTA']:.2f} "
              f"(d={report['tuning_control'][tr]['gain_separately_tuned']['dHOTA_det']:+.2f}, "
              f"p={report['tuning_control'][tr]['gain_separately_tuned']['p']:.4f})", flush=True)

    Path(a.out).write_text(json.dumps(report, indent=1))
    print(f"QSCALE_TUNE_DONE in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
