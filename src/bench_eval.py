#!/usr/bin/env python3
"""Standard-protocol MOT evaluation for VisDrone2019-MOT and UAVDT-M.

VisDrone protocol (official toolkit: evalMOT.m, dropObjects.m, classEval.m)
  * evaluated classes: pedestrian(1), car(4), van(5), truck(6), bus(9);
  * boxes of category 0 (ignored region) and 11 (others) are removed and
    rasterised into an ignore mask; every GT or result box with >= 50 % of
    its area inside the mask is removed;
  * matching is class-wise (IoU 0.5) per sequence.
UAVDT-M: classes car(1) / truck(2) / bus(3); ignore regions from the
official *_gt_ignore.txt (same 50 % rule).

Metrics are TrackEval's HOTA / CLEAR / Identity, computed per (class,
sequence) on data dicts built here, and combined
  * "det"  : sum of counts over all classes and sequences (TrackEval
             det-averaged class combination; equals pooling every match);
  * "cls"  : mean over classes of the per-class combined scores.
A CLEAR subclass records per-frame TP / FN / FP / IDSW, so dose-binned MOTA
uses exactly the matching of the headline MOTA.
"""
import os
import sys
from pathlib import Path

import numpy as np

# Upstream TrackEval references deprecated NumPy 1.x aliases removed in NumPy 2.0.
if int(np.__version__.split(".")[0]) >= 2:
    for _alias, _builtin in (("float", float), ("int", int), ("bool", bool),
                             ("object", object), ("str", str)):
        if _alias not in np.__dict__:
            setattr(np, _alias, _builtin)

_REPO_ROOT = Path(__file__).resolve().parent.parent
for _cand in (
    os.environ.get("TRACKEVAL", ""),
    str(_REPO_ROOT / "TrackEval"),
    str(_REPO_ROOT.parent / "TrackEval"),
    str(_REPO_ROOT.parent / "upstream" / "TrackEval"),
    str(Path.cwd() / "TrackEval"),
    "/data/work/TrackEval",
):
    if _cand and os.path.isdir(os.path.join(_cand, "trackeval")):
        if _cand not in sys.path:
            sys.path.insert(0, _cand)
        break

try:
    from trackeval.metrics import CLEAR, HOTA, Identity  # noqa: E402
except ModuleNotFoundError as _exc:
    raise ModuleNotFoundError(
        "TrackEval not found. Clone https://github.com/JonathonLuiten/TrackEval "
        "into ./TrackEval or set TRACKEVAL=/path/to/TrackEval."
    ) from _exc
from scipy.optimize import linear_sum_assignment  # noqa: E402

VISDRONE_EVAL = {1: "pedestrian", 4: "car", 5: "van", 6: "truck", 9: "bus"}
UAVDT_EVAL = {1: "car", 2: "truck", 3: "bus"}

_QUIET = {"PRINT_CONFIG": False}


class FrameCLEAR(CLEAR):
    """TrackEval CLEAR with per-frame event counts (same matching)."""

    def eval_sequence(self, data):
        res = super().eval_sequence(data)
        T = data["num_timesteps"]
        ev = np.zeros((T, 5), dtype=np.int64)      # TP FN FP IDSW nGT
        if data["num_tracker_dets"] == 0 or data["num_gt_dets"] == 0:
            for t in range(T):
                ng, nt = len(data["gt_ids"][t]), len(data["tracker_ids"][t])
                ev[t] = (0, ng, nt, 0, ng)
            res["frame_events"] = ev
            return res
        n_gt = data["num_gt_ids"]
        prev_tr = np.nan * np.zeros(n_gt)
        prev_step = np.nan * np.zeros(n_gt)
        for t, (g, k) in enumerate(zip(data["gt_ids"], data["tracker_ids"])):
            if len(g) == 0:
                ev[t] = (0, 0, len(k), 0, 0)
                continue
            if len(k) == 0:
                ev[t] = (0, len(g), 0, 0, len(g))
                continue
            sim = data["similarity_scores"][t]
            score = (k[np.newaxis, :] == prev_step[g[:, np.newaxis]])
            score = 1000 * score + sim
            score[sim < self.threshold - np.finfo("float").eps] = 0
            r, c = linear_sum_assignment(-score)
            ok = score[r, c] > 0 + np.finfo("float").eps
            r, c = r[ok], c[ok]
            mg, mt = g[r], k[c]
            pm = prev_tr[mg]
            sw = int(np.sum(~np.isnan(pm) & (mt != pm)))
            prev_tr[mg] = mt
            prev_step[:] = np.nan
            prev_step[mg] = mt
            ev[t] = (len(mg), len(g) - len(mg), len(k) - len(mg), sw, len(g))
        tot = ev.sum(0)
        assert (tot[0], tot[1], tot[2], tot[3]) == (
            res["CLR_TP"], res["CLR_FN"], res["CLR_FP"], res["IDSW"]), \
            "per-frame events disagree with TrackEval CLEAR"
        res["frame_events"] = ev
        return res


_METRICS = None


def metrics():
    global _METRICS
    if _METRICS is None:
        _METRICS = {"HOTA": HOTA(_QUIET), "CLEAR": FrameCLEAR(_QUIET),
                    "Identity": Identity(_QUIET)}
    return _METRICS


def iou_xyxy(a, b):
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-12)


def _int_ign(ign, W, H):
    g = np.asarray(ign, float).reshape(-1, 4)
    g = np.stack([np.clip(np.floor(g[:, 0]), 0, W), np.clip(np.floor(g[:, 1]), 0, H),
                  np.clip(np.ceil(g[:, 2]), 0, W), np.clip(np.ceil(g[:, 3]), 0, H)],
                 1).astype(np.int64)
    return g[(g[:, 2] > g[:, 0]) & (g[:, 3] > g[:, 1])]


def ignore_keep(boxes, ign, W, H):
    """Keep-mask for xyxy boxes: < 50 % of the box area inside ignore mask.

    Mirrors dropObjects.m: the mask is the union of the ignore boxes on the
    integer pixel grid; coverage is measured on the clipped integer box.
    Computed box-locally (exactly equal to rasterising the full frame).
    """
    if not len(boxes) or ign is None or not len(ign):
        return np.ones(len(boxes), bool)
    g = _int_ign(ign, W, H)
    keep = np.ones(len(boxes), bool)
    if not len(g):
        return keep
    b = np.asarray(boxes, float)
    bi = np.stack([np.clip(np.round(b[:, 0]), 0, W), np.clip(np.round(b[:, 1]), 0, H),
                   np.clip(np.round(b[:, 2]), 0, W), np.clip(np.round(b[:, 3]), 0, H)],
                  1).astype(np.int64)
    ix1 = np.maximum(bi[:, None, 0], g[None, :, 0])
    iy1 = np.maximum(bi[:, None, 1], g[None, :, 1])
    ix2 = np.minimum(bi[:, None, 2], g[None, :, 2])
    iy2 = np.minimum(bi[:, None, 3], g[None, :, 3])
    hit = (ix2 > ix1) & (iy2 > iy1)
    nhit = hit.sum(1)
    for j in np.flatnonzero(nhit):
        a, bb, c, d = bi[j]
        if c <= a or d <= bb:
            continue
        area = (c - a) * (d - bb)
        ks = np.flatnonzero(hit[j])
        if len(ks) == 1:
            k = ks[0]
            cov = (ix2[j, k] - ix1[j, k]) * (iy2[j, k] - iy1[j, k])
        else:
            m = np.zeros((d - bb, c - a), bool)
            for k in ks:
                m[iy1[j, k] - bb:iy2[j, k] - bb, ix1[j, k] - a:ix2[j, k] - a] = True
            cov = int(m.sum())
        keep[j] = cov / area < 0.5
    return keep


def _ignore_keep_dense(boxes, ign, W, H):
    """Reference implementation (full-frame raster) for the self-test."""
    m = np.zeros((H, W), np.uint8)
    for x1, y1, x2, y2 in _int_ign(ign, W, H):
        m[y1:y2, x1:x2] = 1
    ii = np.zeros((H + 1, W + 1), np.int64)
    ii[1:, 1:] = m.cumsum(0).cumsum(1)
    keep = np.ones(len(boxes), bool)
    for j, (x1, y1, x2, y2) in enumerate(boxes):
        a, b = int(np.clip(round(x1), 0, W)), int(np.clip(round(y1), 0, H))
        c, d = int(np.clip(round(x2), 0, W)), int(np.clip(round(y2), 0, H))
        if c <= a or d <= b:
            continue
        cov = ii[d, c] - ii[b, c] - ii[d, a] + ii[b, a]
        keep[j] = cov / ((c - a) * (d - b)) < 0.5
    return keep


def build_data(gt, pred, T):
    """gt / pred: {t (0-based): (ids (n,), boxes (n,4) xyxy)} -> TrackEval."""
    gid_map, tid_map = {}, {}
    g_ids, t_ids, sims = [], [], []
    ngd = ntd = 0
    for t in range(T):
        gi, gb = gt.get(t, (np.zeros(0, int), np.zeros((0, 4))))
        ti, tb = pred.get(t, (np.zeros(0, int), np.zeros((0, 4))))
        g_ids.append(np.array([gid_map.setdefault(int(i), len(gid_map))
                               for i in gi], dtype=int))
        t_ids.append(np.array([tid_map.setdefault(int(i), len(tid_map))
                               for i in ti], dtype=int))
        sims.append(iou_xyxy(np.asarray(gb, float), np.asarray(tb, float)))
        ngd += len(gi)
        ntd += len(ti)
    return {"num_timesteps": T, "num_gt_ids": len(gid_map),
            "num_tracker_ids": len(tid_map), "num_gt_dets": ngd,
            "num_tracker_dets": ntd, "gt_ids": g_ids, "tracker_ids": t_ids,
            "similarity_scores": sims}


def contained_keep(boxes, ign):
    """UAVDT rule (evaluateTracking.m): drop result boxes strictly inside
    an ignore box of the same frame; GT is not filtered."""
    if not len(boxes) or ign is None or not len(ign):
        return np.ones(len(boxes), bool)
    b = np.asarray(boxes, float)
    g = np.asarray(ign, float)
    inside = ((b[:, None, 0] > g[None, :, 0]) & (b[:, None, 1] > g[None, :, 1])
              & (b[:, None, 2] < g[None, :, 2]) & (b[:, None, 3] < g[None, :, 3]))
    return ~inside.any(1)


def eval_sequence(gt_rows, ign_rows, pred_rows, T, W, H, classes,
                  class_agnostic=False, ign_rule="mask50"):
    """Evaluate one sequence.

    gt_rows   : (N, 7) [t, id, x1, y1, x2, y2, cls]   (t 0-based)
    ign_rows  : (M, 5) [t, x1, y1, x2, y2]
    pred_rows : (K, 7) [t, id, x1, y1, x2, y2, cls]
    classes   : iterable of evaluated class ids
    ign_rule  : "mask50"  VisDrone dropObjects.m (GT and results, >= 50 %
                          of the box inside the union of ignore boxes)
                "contain" UAVDT evaluateTracking.m (results strictly
                          inside one ignore box)
    Returns {cls: {"HOTA": res, "CLEAR": res, "Identity": res}}.
    """
    gt_rows = np.asarray(gt_rows, float).reshape(-1, 7)
    pred_rows = np.asarray(pred_rows, float).reshape(-1, 7)
    ign_rows = np.asarray(ign_rows, float).reshape(-1, 5)
    ign = {}
    for r in ign_rows:
        ign.setdefault(int(r[0]), []).append(r[1:5])
    classes = list(classes)
    if class_agnostic:
        gt_rows = gt_rows[np.isin(gt_rows[:, 6], classes)].copy()
        pred_rows = pred_rows[np.isin(pred_rows[:, 6], classes)].copy()
        gt_rows[:, 6] = 0
        pred_rows[:, 6] = 0
        classes = [0]
    # drop boxes in ignore regions, frame by frame (class independent)
    def _filter(rows):
        if not len(rows) or not ign:
            return rows
        keep = np.ones(len(rows), bool)
        for t, idx in _group(rows[:, 0]).items():
            if t in ign:
                keep[idx] = (ignore_keep(rows[idx, 2:6], ign[t], W, H)
                             if ign_rule == "mask50" else
                             contained_keep(rows[idx, 2:6], ign[t]))
        return rows[keep]
    if ign_rule == "mask50":
        gt_rows = _filter(gt_rows)
    pred_rows = _filter(pred_rows)
    out = {}
    M = metrics()
    for c in classes:
        g = gt_rows[gt_rows[:, 6] == c]
        p = pred_rows[pred_rows[:, 6] == c]
        gd = {t: (g[idx, 1].astype(int), g[idx, 2:6])
              for t, idx in _group(g[:, 0]).items()}
        pd = {t: (p[idx, 1].astype(int), p[idx, 2:6])
              for t, idx in _group(p[:, 0]).items()}
        data = build_data(gd, pd, T)
        out[c] = {k: m.eval_sequence(data) for k, m in M.items()}
    return out


def _group(col):
    col = np.asarray(col).astype(int)
    order = np.argsort(col, kind="stable")
    keys, starts = np.unique(col[order], return_index=True)
    ends = list(starts[1:]) + [len(col)]
    return {int(k): order[s:e] for k, s, e in zip(keys, starts, ends)}


def combine(per_seq, mode="det"):
    """per_seq: {seq: {cls: {metric: res}}} -> {metric: combined res}."""
    M = metrics()
    out = {}
    for name, m in M.items():
        if mode == "det":
            flat = {f"{s}/{c}": r[name] for s, d in per_seq.items()
                    for c, r in d.items()}
            out[name] = m.combine_sequences(_strip(flat))
        else:
            classes = sorted({c for d in per_seq.values() for c in d})
            per_c = {c: m.combine_sequences(_strip(
                {s: d[c][name] for s, d in per_seq.items() if c in d}))
                for c in classes}
            out[name] = m.combine_classes_class_averaged(per_c)
    return out


def _strip(d):
    return {k: {f: v for f, v in r.items() if f != "frame_events"}
            for k, r in d.items()}


def summary(comb):
    """Flat headline numbers from a combined result."""
    h, c, i = comb["HOTA"], comb["CLEAR"], comb["Identity"]
    return {"HOTA": float(np.mean(h["HOTA"])), "DetA": float(np.mean(h["DetA"])),
            "AssA": float(np.mean(h["AssA"])), "LocA": float(np.mean(h["LocA"])),
            "MOTA": float(c["MOTA"]), "MOTP": float(c["MOTP"]),
            "IDF1": float(i["IDF1"]), "IDP": float(i["IDP"]),
            "IDR": float(i["IDR"]), "IDSW": int(c["IDSW"]),
            "FP": int(c["CLR_FP"]), "FN": int(c["CLR_FN"]),
            "TP": int(c["CLR_TP"]), "MT": int(c["MT"]), "ML": int(c["ML"]),
            "Frag": int(c["Frag"])}


def frame_events(per_cls):
    """Sum per-frame [TP FN FP IDSW nGT] over classes of one sequence."""
    evs = [r["CLEAR"]["frame_events"] for r in per_cls.values()]
    return np.sum(evs, axis=0) if evs else None


def selftest():
    """Perfect, one-switch and ignore-region cases."""
    T = 20
    gt, pr = [], []
    for t in range(T):
        gt += [[t, 1, 10 + 5 * t, 10, 40 + 5 * t, 60, 4],
               [t, 2, 200, 100, 230, 150, 1]]
        pr += [[t, 7, 10 + 5 * t, 10, 40 + 5 * t, 60, 4],
               [t, 8 if t < 10 else 9, 200, 100, 230, 150, 1]]
    r = eval_sequence(gt, [], pr, T, 640, 480, VISDRONE_EVAL)
    s = summary(combine({"a": r}))
    print("one switch:", {k: round(s[k], 4) for k in
                          ("HOTA", "MOTA", "IDF1", "IDSW", "FP", "FN")})
    assert s["IDSW"] == 1 and s["FP"] == 0 and s["FN"] == 0
    # a false positive fully inside an ignore region is removed
    pr2 = pr + [[t, 99, 400, 400, 420, 420, 4] for t in range(T)]
    ign = [[t, 390, 390, 450, 450] for t in range(T)]
    s2 = summary(combine({"a": eval_sequence(gt, ign, pr2, T, 640, 480,
                                             VISDRONE_EVAL)}))
    s3 = summary(combine({"a": eval_sequence(gt, [], pr2, T, 640, 480,
                                             VISDRONE_EVAL)}))
    print("ignored FP:", s2["FP"], "not ignored FP:", s3["FP"])
    assert s2["FP"] == 0 and s3["FP"] == T
    # class-wise: right box, wrong class -> FP + FN
    pr4 = [[t, 7, 10 + 5 * t, 10, 40 + 5 * t, 60, 5] for t in range(T)]
    s4 = summary(combine({"a": eval_sequence(gt, [], pr4, T, 640, 480,
                                             VISDRONE_EVAL)}))
    s5 = summary(combine({"a": eval_sequence(gt, [], pr4, T, 640, 480,
                                             VISDRONE_EVAL,
                                             class_agnostic=True)}))
    print("wrong class: class-wise FP/FN", s4["FP"], s4["FN"],
          "| agnostic FP/FN", s5["FP"], s5["FN"])
    assert s4["FP"] == T and s5["FP"] == 0
    ev = frame_events(eval_sequence(gt, [], pr, T, 640, 480, VISDRONE_EVAL))
    assert ev[:, 3].sum() == 1 and ev[10, 3] == 1
    # box-local ignore coverage == full-frame raster, random overlaps
    rng = np.random.default_rng(1)
    for _ in range(200):
        W_, H_ = 320, 240
        g = rng.uniform(0, 300, (rng.integers(1, 6), 2))
        g = np.concatenate([g, g + rng.uniform(5, 120, g.shape)], 1)
        bx = rng.uniform(-20, 300, (40, 2))
        bx = np.concatenate([bx, bx + rng.uniform(1, 60, bx.shape)], 1)
        assert (ignore_keep(bx, g, W_, H_) ==
                _ignore_keep_dense(bx, g, W_, H_)).all()
    print("selftest OK")


if __name__ == "__main__":
    selftest()
