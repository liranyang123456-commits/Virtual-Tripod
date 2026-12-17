#!/usr/bin/env python3
"""Stage B/C of the standard-protocol benchmark: track and evaluate.

Runs <tracker> x <cmc arm> on the Stage-A caches (bench_prep.py) of a
dataset split and evaluates every sequence with bench_eval (TrackEval
HOTA / CLEAR / Identity; VisDrone / UAVDT class and ignore-region rules).

Tracking is per class (one tracker instance per evaluated class, the
standard multi-class protocol); every instance replays the same
precomputed warps, so CMC arms differ only in the warp. `off` builds the
tracker with use_cmc=False.

Outputs, per arm, in <out>/<tracker>__<cmc>/:
  <seq>.txt   MOT rows  frame,id,x,y,w,h,conf,cls,-1,-1  (frame 1-based)
  <seq>.pkl   {"cw": per-class TrackEval results, "ca": class-agnostic}
  summary.json  combined det-averaged / class-averaged headline metrics
"""
import argparse
import dataclasses
import json
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import bench_data
import bench_eval
import uccmc
from bench_prep import cache_dir, load_dets

ID_STRIDE = 1_000_000


class ReplayCMC:
    """BoxMOT CMC adapter replaying precomputed per-frame warps."""

    grayscale = False
    requires_frame_pixels = False

    def __init__(self, warps):
        self.warps = warps.astype(np.float64)
        self.k = 0

    def apply(self, img, dets=None):
        H = self.warps[self.k] if self.k < len(self.warps) else np.eye(3)
        self.k += 1
        if np.allclose(H[2], (0.0, 0.0, 1.0)):           # affine family
            return H[:2, :3].astype(np.float32).copy()
        return H.astype(np.float32).copy()               # projective

    def reset(self):
        self.k = 0


BUF = {"delta": 0.0, "rel": 0.0}       # association buffer of this frame


def install_buffer_patch():
    """Route BoxMOT's IoU association through an expanded-box IoU.

    Boxes of both sides grow by `delta` px (absolute) plus `rel` x size
    (C-BIoU-style relative buffer) before the IoU; with both zero the
    original function is called unchanged.  Must run before trackers are
    built (AssociationFunction resolves the function at init)."""
    from boxmot.trackers.common.association import iou as _iou
    A = _iou.AssociationFunction
    if getattr(A.iou_batch, "_buffered", False):
        return
    orig = A.iou_batch

    def grow(b, d, r):
        b = np.array(b, dtype=np.float64, copy=True)
        w = b[..., 2] - b[..., 0]
        h = b[..., 3] - b[..., 1]
        b[..., 0] -= d + r * w
        b[..., 2] += d + r * w
        b[..., 1] -= d + r * h
        b[..., 3] += d + r * h
        return b

    def buffered(b1, b2):
        k = uccmc.STATE["k"]
        if k > 0.0:                    # UC-CMC uncertainty-scaled gate
            b1, b2 = uccmc.grow_uncertain(b1, k), uccmc.grow_uncertain(b2, k)
        d, r = BUF["delta"], BUF["rel"]
        if d == 0.0 and r == 0.0:
            return orig(b1, b2)
        return orig(grow(b1, d, r), grow(b2, d, r))

    buffered._buffered = True
    A.iou_batch = staticmethod(buffered)

    # The UC-CMC gate must reach every IoU-family geometry a tracker may
    # use (Hybrid-SORT defaults to DIoU).  Only the gate is added here; the
    # fixed/relative buffer study keeps its original iou_batch-only scope.
    def gated(fn):
        def wrapped(b1, b2):
            k = uccmc.STATE["k"]
            if k > 0.0:
                b1 = uccmc.grow_uncertain(b1, k)
                b2 = uccmc.grow_uncertain(b2, k)
            return fn(b1, b2)
        wrapped._buffered = True
        return staticmethod(wrapped)

    for name in ("giou_batch", "diou_batch", "ciou_batch", "hmiou_batch"):
        setattr(A, name, gated(getattr(A, name)))


def frame_buffers(spec, warps, dose, T, W, H):
    """Per-frame (delta, rel) from a buffer spec.

    spec: {"mode": "fixed", "delta": px} | {"mode": "rel", "r": x}
          | {"mode": "dose", "d0": px, "k": x, "src": "speed"|"accel",
             "cap": px}
    The dose signal is causal: the centre displacement of the frame's own
    CMC warp (or, without CMC, the phase-correlation translation)."""
    d = np.zeros(T)
    r = np.zeros(T)
    if not spec:
        return d, r
    m = spec.get("mode")
    if m == "fixed":
        d[:] = spec["delta"]
    elif m == "rel":
        r[:] = spec["r"]
    elif m == "dose":
        if warps is not None:
            c = np.array([W / 2, H / 2, 1.0])
            q = warps @ c
            v = q[:, :2] / q[:, 2:3] - c[:2]
        else:
            v = np.stack([np.nan_to_num(dose[0]), np.nan_to_num(dose[1])], 1)
        speed = np.hypot(v[:, 0], v[:, 1])
        acc = np.r_[0.0, np.hypot(*np.diff(v, axis=0).T)]
        sig = acc if spec.get("src", "accel") == "accel" else speed
        d[:] = spec.get("d0", 0.0) + spec["k"] * sig
        if "cap" in spec:
            d[:] = np.minimum(d, spec["cap"])
        r[:] = spec.get("r", 0.0)
    else:
        raise ValueError(spec)
    return d, r


def build(name, cmc_on, overrides, reid=False):
    import importlib
    if name == "sfsort":
        from boxmot.trackers.sfsort.tracker import SFSORT
        from boxmot.trackers.sfsort.config import SFSORTConfig
        cfg = dataclasses.replace(SFSORTConfig(), **overrides)
        return SFSORT(config=cfg)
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
        kw["use_embeddings"] = bool(reid)
    elif reid:
        raise ValueError(f"{name} has no appearance path")
    kw.update(overrides)
    cfg = dataclasses.replace(base, **kw)
    T = getattr(tm, tn)
    try:
        return T(config=cfg, reid=None)
    except TypeError:
        return T(config=cfg)


UC_K = float(os.environ.get("UCCMC_K", "2.0"))


def uc_arm(cmc):
    """UC-CMC arm spec, or None. uc_f / uc_fc / uc_fb / uc_fcb replay the
    fallback warps (uccmc_prep.py) with covariance (c) and gate (b);
    uc_fg<px> grows every box by a constant px (matched-size control);
    ucg<sigma>_<px> does the same on the sof_n<sigma> warps;
    ucn<sigma> replays sof_n<sigma> with the known rotation noise added to
    the SOF statistics (mechanism test of the covariance component)."""
    if cmc in ("uc_f", "uc_fc", "uc_fb", "uc_fcb"):
        return {"warp_arm": "uc_f", "fallback": True, "cov": "c" in cmc[3:],
                "k": UC_K if cmc.endswith("b") else 0.0, "noise_deg": 0.0}
    if cmc.startswith("uc_fg"):        # constant-gate control: same warps,
        return {"warp_arm": "uc_f", "fallback": True, "cov": False,  # gate
                "k": UC_K, "noise_deg": 0.0, "const": float(cmc[5:])}  # px
    if cmc.startswith("ucg"):          # ucg<sigma>_<px>: sof_n<sigma> warps,
        sig, px = cmc[3:].split("_")   # constant gate, no covariance
        return {"warp_arm": f"sof_n{sig}", "fallback": False, "cov": False,
                "k": UC_K, "noise_deg": 0.0, "const": float(px)}
    if cmc.startswith("ucn"):
        return {"warp_arm": f"sof_n{cmc[3:]}", "fallback": False, "cov": True,
                "k": UC_K, "noise_deg": float(cmc[3:])}
    return None


def uc_frame_stats(dataset, split, det_tag, seq, uc):
    root = cache_dir(dataset, split)
    stats = np.load(root / "cmc" / det_tag / "uc_stats" / f"{seq.name}.npy")
    if uc.get("const"):                # every box grows by `const` px
        e = (uc["const"] / uc["k"]) ** 2
        return [None] + [{"n": 0, "extra": e} for _ in stats[1:]]
    cal = json.loads((root.parent / f"uccmc_calib_{seq_dataset(dataset)}_"
                      f"{UC_CALIB_TAG.get(det_tag, det_tag)}.json"
                      ).read_text())
    bad = np.zeros(len(stats), bool)
    if uc["fallback"]:
        bad = stats[:, 0] != uccmc.OK
        bad[0] = False
    var = cal["fallback_var_work2"] * (seq.W / 256.0) ** 2
    fst = uccmc.frame_stats(stats, bad, seq.W, seq.H, var,
                            cal["fallback_rot2_rad2"])
    if uc["noise_deg"] > 0:
        r2 = np.deg2rad(uc["noise_deg"]) ** 2
        for f in fst[1:]:
            f["rot2"] = f.get("rot2", 0.0) + r2
    return fst


def seq_dataset(dataset):
    """Calibration source: VisDrone val serves both benchmarks (the
    fallback variance is stored in 256-px working units)."""
    return "visdrone"


UC_CALIB_TAG = {"v11l_1024": "v11l_1280", "v8n_1024": "v8n_1024"}


def run_tracking(tracker, cmc, seq, dets, warps, overrides, agnostic,
                 buffer=None, dose=None, embs=None, fstats=None):
    """embs: optional per-frame embeddings aligned with dets (bench_reid);
    when given, the tracker runs with its appearance path enabled."""
    classes = (None,) if agnostic else seq.classes
    install_buffer_patch()
    uc = uc_arm(cmc)
    if uc is not None:
        uccmc.install_state_patch()
    uccmc.STATE.update(stats=None, cov=False, k=0.0)
    bd, br = frame_buffers(buffer, warps, dose, seq.T, seq.W, seq.H)
    trk = {}
    feed = {"e": None, "calls": 0}

    def resolver(*, geometry, embeddings=None, frame=None, detections=None,
                 scores=None, class_ids=None):
        # BoxMOT 26 resolves embeddings inside update(); packed NumPy input
        # has no embedding field, so the precomputed rows of this frame are
        # supplied here (instead of running the tracker's own ReID model).
        e = feed["e"]
        if e is None or len(e) != len(geometry):
            raise RuntimeError("embedding rows out of sync with detections")
        feed["calls"] += 1
        return e

    for c in classes:
        tr = build(tracker, cmc != "off", overrides, reid=embs is not None)
        if embs is not None:
            tr._resolve_input_embeddings = resolver
        if cmc != "off":
            if getattr(tr, "cmc", None) is None:
                raise RuntimeError(f"{tracker}: no CMC slot to replay into")
            tr.cmc = (ReplayCMC(warps) if uc is None else
                      uccmc.ReplayUC(warps, fstats, uc["cov"], uc["k"]))
        trk[c] = tr
    dummy = np.zeros((seq.H, seq.W, 3), np.uint8)
    rows = []
    for t in range(seq.T):
        d = dets[t].astype(np.float64)
        valid = (d[:, 2] > d[:, 0]) & (d[:, 3] > d[:, 1])
        BUF["delta"], BUF["rel"] = float(bd[t]), float(br[t])
        for ci, c in enumerate(classes):
            sel = valid if c is None else (valid & (d[:, 5] == c))
            dc = d[sel]
            if embs is not None:
                feed["e"] = np.ascontiguousarray(embs[t][sel], np.float32)
            r = trk[c].update(np.ascontiguousarray(dc), dummy)
            if isinstance(r, tuple):
                r = r[0]
            if r is None or not len(r):
                continue
            r = np.asarray(r, np.float64)
            cls = r[:, 6] if c is None else np.full(len(r), c)
            rows.append(np.stack([np.full(len(r), t), r[:, 4] + ci * ID_STRIDE,
                                  r[:, 0], r[:, 1], r[:, 2], r[:, 3], cls,
                                  r[:, 5]], 1))
    BUF["delta"], BUF["rel"] = 0.0, 0.0
    uccmc.STATE.update(stats=None, cov=False, k=0.0)
    if embs is not None and feed["calls"] != seq.T * len(classes):
        raise RuntimeError(f"embeddings fed {feed['calls']} times for "
                           f"{seq.T * len(classes)} updates ({tracker})")
    if cmc != "off":
        for c, tr in trk.items():
            k = getattr(tr.cmc, "k", None)
            if k != seq.T:
                raise RuntimeError(f"replay out of sync: {k} calls for "
                                   f"{seq.T} frames ({tracker}, class {c})")
    return np.concatenate(rows, 0) if rows else np.zeros((0, 8))


def write_mot(path, rows):
    with open(path, "w") as f:
        for t, i, x1, y1, x2, y2, c, s in rows:
            f.write(f"{int(t) + 1},{int(i)},{x1:.2f},{y1:.2f},{x2 - x1:.2f},"
                    f"{y2 - y1:.2f},{s:.4f},{int(c)},-1,-1\n")


def process(job):
    (dataset, split, det_tag, tracker, cmc, name, out_dir, overrides,
     agnostic, e5compat, buffer, suffix, reid) = job
    arm_dir = Path(out_dir) / f"{tracker}__{cmc}{suffix}"
    pk = arm_dir / f"{name}.pkl"
    if pk.exists():
        return name, tracker, cmc, "cached"
    t0 = time.time()
    seq = [s for s in bench_data.load(dataset, split) if s.name == name][0]
    root = cache_dir(dataset, split)
    dets = load_dets(root / "det" / det_tag / f"{name}.npz")
    uc = uc_arm(cmc)
    warps = (None if cmc == "off" else
             np.load(root / "cmc" / det_tag /
                     (cmc if uc is None else uc["warp_arm"]) / f"{name}.npy"))
    fstats = (None if uc is None else
              uc_frame_stats(dataset, split, det_tag, seq, uc))
    if e5compat:                       # E5 regression: all 10 classes
        seq = e5_gt(seq)
    agnostic = agnostic or seq.agnostic
    dose = None
    if buffer:
        z = np.load(root / "dose" / f"{name}.npz")
        dose = (z["vx"], z["vy"])
    embs = None
    if reid:
        from bench_reid import emb_path, load_embs
        embs = load_embs(emb_path(dataset, split, det_tag, reid, name), dets)
    pred = run_tracking(tracker, cmc, seq, dets, warps, overrides, agnostic,
                        buffer=buffer, dose=dose, embs=embs, fstats=fstats)
    if seq.agnostic:                   # class-agnostic benchmark (UAVDT)
        pred[:, 6] = seq.classes[0]
    arm_dir.mkdir(parents=True, exist_ok=True)
    write_mot(arm_dir / f"{name}.txt", pred)
    p7 = pred[:, :7]
    ign = np.zeros((0, 5)) if e5compat else seq.ign
    kw = dict(ign_rule=seq.ign_rule)
    res = {"cw": None if (e5compat or seq.agnostic) else
           bench_eval.eval_sequence(seq.gt, ign, p7, seq.T, seq.W, seq.H,
                                    seq.classes, **kw),
           "ca": bench_eval.eval_sequence(
               seq.gt, ign, p7, seq.T, seq.W, seq.H, seq.classes,
               class_agnostic=True, **kw)}
    with open(pk, "wb") as f:
        pickle.dump(res, f)
    return name, tracker, cmc, f"{time.time() - t0:.0f}s"


def e5_gt(seq):
    """E5 protocol: GT = categories 1-10 with score 1, no ignore regions."""
    import copy
    root = os.path.dirname(os.path.dirname(seq.frames[0]))
    ann = os.path.join(os.path.dirname(root), "annotations",
                       f"{seq.name}.txt")
    a = np.loadtxt(ann, delimiter=",", ndmin=2)
    a = a[(a[:, 4] > 0) & (a[:, 5] > 0) & (a[:, 6] > 0) &
          np.isin(a[:, 7], range(1, 11))]
    s = copy.copy(seq)
    s.gt = np.stack([a[:, 0] - 1, a[:, 1], a[:, 2], a[:, 3],
                     a[:, 2] + a[:, 4], a[:, 3] + a[:, 5], a[:, 7]], 1)
    s.classes = tuple(range(1, 11))
    return s


def combine_arm(arm_dir, names):
    per = {}
    for n in names:
        p = Path(arm_dir) / f"{n}.pkl"
        if p.exists():
            with open(p, "rb") as f:
                per[n] = pickle.load(f)
    out = {"n_seq": len(per)}
    for key in ("cw", "ca"):
        sub = {n: r[key] for n, r in per.items() if r.get(key) is not None}
        if not sub:
            continue
        out[key] = {"det": bench_eval.summary(bench_eval.combine(sub, "det")),
                    "cls": bench_eval.summary(bench_eval.combine(sub, "cls")),
                    "per_seq": {n: bench_eval.summary(
                        bench_eval.combine({n: r}, "det"))
                        for n, r in sub.items()}}
    with open(Path(arm_dir) / "summary.json", "w") as f:
        json.dump(out, f, indent=1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--det-tag", required=True)
    ap.add_argument("--trackers", default="bytetrack,ocsort")
    ap.add_argument("--cmc", default="off,sof")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cfg", default="{}",
                    help="JSON overrides applied to every tracker config")
    ap.add_argument("--agnostic", action="store_true",
                    help="one class-agnostic tracker instead of per-class")
    ap.add_argument("--e5compat", action="store_true")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--only", default="")
    ap.add_argument("--buffer", default="",
                    help="JSON association-buffer spec (see frame_buffers)")
    ap.add_argument("--suffix", default="",
                    help="appended to the arm directory name")
    ap.add_argument("--reid", default="",
                    help="embedding tag from bench_reid.py: enables the "
                         "trackers' appearance path (use with --suffix)")
    a = ap.parse_args()
    if a.reid and not a.suffix:
        ap.error("--reid needs a --suffix so appearance arms get their own "
                 "directories")
    seqs = [s.name for s in bench_data.load(a.dataset, a.split)]
    if a.only:
        seqs = [s for s in seqs if s in a.only.split(",")]
    ov = json.loads(a.cfg)
    buf = json.loads(a.buffer) if a.buffer else None
    jobs = [(a.dataset, a.split, a.det_tag, tr, cm, n, a.out, ov,
             a.agnostic, a.e5compat, buf, a.suffix, a.reid)
            for tr in a.trackers.split(",") for cm in a.cmc.split(",")
            for n in seqs]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for name, tr, cm, msg in ex.map(process, jobs):
            print(f"[{tr}/{cm}/{name}] {msg}", flush=True)
    for tr in a.trackers.split(","):
        for cm in a.cmc.split(","):
            s = combine_arm(Path(a.out) / f"{tr}__{cm}{a.suffix}", seqs)
            for key in ("cw", "ca"):
                if key in s:
                    d = s[key]["det"]
                    print(f"{tr:10s} {cm + a.suffix:18s} {key} HOTA {d['HOTA']:.4f} "
                          f"MOTA {d['MOTA']:.4f} IDF1 {d['IDF1']:.4f} "
                          f"AssA {d['AssA']:.4f} DetA {d['DetA']:.4f} "
                          f"IDSW {d['IDSW']} FP {d['FP']} FN {d['FN']}",
                          flush=True)
    print(f"TRACK_DONE {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
