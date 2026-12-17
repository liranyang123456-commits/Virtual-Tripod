#!/usr/bin/env python3
"""E5 analysis: within-sequence dose-binned MOT metrics across CMC arms.

Works for the four-arm E5 (default --ref gated) and for the E5b estimator
ladder (--ref sof192); arms are read from the result files.

Dose signals (per frame): speed = |global translation| (px/frame, phase
correlation), accel = |v_k - v_{k-1}|, nspeed = speed / median GT height.
Frames are ranked *within* their sequence and pooled into rank bins, so
cross-sequence level differences (scene, detector recall) cancel and only
the within-sequence dose ordering remains.
"""
import argparse
import glob
import json
import pickle
from pathlib import Path

import numpy as np

from exp_e5_mot_v2 import iou_matrix, load_gt, vr

ARMS = ("off", "naive", "gated", "oracle")
PAIRS = (("gated-off", "gated", "off"), ("gated-naive", "gated", "naive"),
         ("oracle-gated", "oracle", "gated"))
CELL_ARM = "gated"           # arm used in the per-sequence table and figure


def load(d):
    return [json.load(open(f)) for f in sorted(glob.glob(f"{d}/*.json"))]


def dose(r, key, lag=1):
    vx, vy, rp = (np.array(r["dose"][k]) for k in ("vx", "vy", "resp"))
    v = np.hypot(vx, vy)
    a = np.hypot(np.diff(vx, prepend=np.nan), np.diff(vy, prepend=np.nan))
    x = {"speed": v, "accel": a,
         "nspeed": v / max(r.get("median_gt_h") or 1.0, 1.0)}[key]
    if lag > 1:                       # trailing max over `lag` frames
        x = np.array([np.nanmax(x[max(0, k - lag + 1):k + 1])
                      if np.isfinite(x[max(0, k - lag + 1):k + 1]).any()
                      else np.nan for k in range(len(x))])
    return x, rp


def ev(r, arm):
    return np.array(r["arms"][arm]["events"], dtype=float)  # fid,FP,MISS,SW,nGT


def mota(c):
    """c = [FP, FN, SW, nGT]"""
    return 1 - c[:3].sum() / max(c[3], 1)


def det_hits(res):
    """Per-frame GT boxes matched (IoU>=0.5) by a detection with conf>=0.6."""
    out = {}
    for r in res:
        p = next((c / f"{r['seq']}.pkl" for c in
                  (Path(f"/data/work/e5_cache_{r.get('split', 'val')}"),
                   Path("/data/work/e5_cache")) if (c / f"{r['seq']}.pkl").exists()),
                 None)
        if p is None:
            continue
        dets = pickle.load(open(p, "rb"))
        gt, _ = load_gt(f"{vr(r.get('split', 'val'))}/annotations/{r['seq']}.txt")
        h = np.zeros(len(dets))
        for fid, (_, gb) in gt.items():
            if fid - 1 >= len(dets):
                continue
            d = dets[fid - 1]
            d = d[d[:, 4] >= 0.6] if len(d) else d
            if len(d) and len(gb):
                h[fid - 1] = (iou_matrix(gb, d).max(1) >= 0.5).sum()
        out[r["seq"]] = h
    return out


def _spearman(a, b):
    try:
        from scipy.stats import spearmanr
        return float(spearmanr(a, b).correlation)
    except Exception:
        return float("nan")


def _wilcoxon(d):
    try:
        from scipy.stats import wilcoxon
        return float(wilcoxon(d).pvalue) if (d != 0).any() else 1.0
    except Exception:
        return float("nan")


def set_summary(res, tag):
    print(f"\n===== SET {tag}: {len(res)} seqs")
    n = sum(r["arms"]["off"]["m"]["num_objects"] for r in res)
    for arm in ARMS:
        fp = sum(r["arms"][arm]["m"]["num_false_positives"] for r in res)
        fn = sum(r["arms"][arm]["m"]["num_misses"] for r in res)
        sw = sum(r["arms"][arm]["m"]["num_switches"] for r in res)
        idf = np.mean([r["arms"][arm]["m"]["idf1"] for r in res])
        print(f"  {arm:7s} MOTA_pooled {1 - (fp + fn + sw) / n:.4f}  "
              f"IDF1_mean {idf:.4f}  FP {int(fp)} FN {int(fn)} IDSW {int(sw)}")
    for name, a, b in PAIRS:
        d = np.array([r["arms"][a]["m"]["mota"] - r["arms"][b]["m"]["mota"]
                      for r in res])
        di = np.array([r["arms"][a]["m"]["idf1"] - r["arms"][b]["m"]["idf1"]
                       for r in res])
        print(f"  {name:14s} dMOTA mean {d.mean():+.4f} {(d > 0).sum()}/{len(d)} pos "
              f"p={_wilcoxon(d):.3f}   dIDF1 mean {di.mean():+.4f} "
              f"({(di > 0).sum()}/{len(di)} pos)")


def bins_table(res, key, nb=5, lag=1, resp_min=0.2, hits=None, boot=1000,
               seed=0, verbose=True):
    acc = {arm: np.zeros((nb, 4)) for arm in ARMS}        # FP, FN, SW, nGT
    dsum, nfr, hsum = np.zeros(nb), np.zeros(nb), np.zeros(nb)
    per = []
    for r in res:
        x, rp = dose(r, key, lag)
        ok = np.isfinite(x) & (rp >= resp_min)
        idx = np.flatnonzero(ok)
        if len(idx) < nb * 5:
            continue
        rank = np.argsort(np.argsort(x[idx])) / max(1, len(idx) - 1)
        b = np.minimum((rank * nb).astype(int), nb - 1)
        dsum += np.bincount(b, weights=x[idx], minlength=nb)
        nfr += np.bincount(b, minlength=nb)
        if hits and hits.get(r["seq"]) is not None:
            hsum += np.bincount(b, weights=hits[r["seq"]][idx], minlength=nb)
        ps = {}
        for arm in ARMS:
            e = ev(r, arm)[idx]
            s = np.stack([np.bincount(b, weights=e[:, c], minlength=nb)
                          for c in range(1, 5)], axis=1)
            acc[arm] += s
            ps[arm] = s
        per.append(ps)
    ng = acc["off"][:, 3]
    out = {"key": key, "lag": lag, "resp_min": resp_min,
           "dose": (dsum / np.maximum(nfr, 1)).tolist(),
           "frames": nfr.tolist(), "nGT": ng.tolist(),
           "recall60": (hsum / np.maximum(ng, 1)).tolist(),
           "mota": {}, "delta": {}, "decomp": {}}
    rng = np.random.default_rng(seed)
    for k in range(nb):
        m = {arm: mota(acc[arm][k]) for arm in ARMS}
        o, g = acc["off"][k], acc[CELL_ARM][k]
        dec = ((o[1] - g[1]) / max(o[3], 1) * 100,      # fewer FN
               (o[2] - g[2]) / max(o[3], 1) * 100,      # fewer IDSW
               (o[0] - g[0]) / max(o[3], 1) * 100)      # fewer FP
        dl = {}
        for name, a, b in PAIRS:
            bs = []
            for _ in range(boot):
                pick = rng.integers(0, len(per), len(per))
                bs.append(mota(sum(per[i][a][k] for i in pick))
                           - mota(sum(per[i][b][k] for i in pick)))
            lo, hi = np.percentile(bs, [2.5, 97.5])
            dl[name] = (m[a] - m[b], float(lo), float(hi))
        out["mota"][k], out["delta"][k], out["decomp"][k] = m, dl, dec
    if verbose:
        print(f"\n===== {key.upper()} (within-seq rank bins, lag={lag}, "
              f"resp>={resp_min})  seqs={len(per)}")
        for k in range(nb):
            print(f" bin {k} dose {out['dose'][k]:7.2f} nGT {int(ng[k]):6d} "
                  f"rec60 {out['recall60'][k]:.3f} | " +
                  " ".join(f"{a}={out['mota'][k][a]:.4f}" for a in ARMS))
            print("      vs off: " + "  ".join(
                f"{a} {out['delta'][k][f'{a}-off'][0]:+.4f}"
                f"{'*' if (out['delta'][k][f'{a}-off'][1] > 0 or out['delta'][k][f'{a}-off'][2] < 0) else ' '}"
                for a in ARMS if a != "off"))
        ref = next((b for _, _, b in PAIRS if b != "off"), None)
        if ref is not None:
            for k in range(nb):
                print(f"      bin {k} vs {ref}: " +
                      "  ".join(f"{a} {out['delta'][k][f'{a}-{ref}'][0]:+.4f}"
                                f"{'*' if (out['delta'][k][f'{a}-{ref}'][1] > 0 or out['delta'][k][f'{a}-{ref}'][2] < 0) else ' '}"
                                for a in ARMS if a not in ("off", ref)))
    return out


def high_low(res, key, lag=1, resp_min=0.2, verbose=True):
    """Per-sequence low/high dose halves; paired test of each pair's gain."""
    rows = []
    for r in res:
        x, rp = dose(r, key, lag)
        ok = np.isfinite(x) & (rp >= resp_min)
        if ok.sum() < 20:
            continue
        med = np.nanmedian(x[ok])
        hi, lo = ok & (x > med), ok & (x <= med)
        m = {}
        for arm in ARMS:
            e = ev(r, arm)
            m[arm] = (mota(e[hi, 1:5].sum(0)), mota(e[lo, 1:5].sum(0)))
        rows.append({"seq": r["seq"], "split": r.get("split", "val"),
                     "dose_hi": float(x[hi].mean()), "dose_lo": float(x[lo].mean()),
                     "m": m})
    out = {}
    for name, a, b in PAIRS:
        d_hi = np.array([t["m"][a][0] - t["m"][b][0] for t in rows])
        d_lo = np.array([t["m"][a][1] - t["m"][b][1] for t in rows])
        dd = d_hi - d_lo
        out[name] = {"hi": d_hi.tolist(), "lo": d_lo.tolist(),
                     "hi-lo": (float(dd.mean()), _wilcoxon(dd))}
        for t, h, l in zip(rows, d_hi, d_lo):
            t[f"gain_hi_{name}"], t[f"gain_lo_{name}"] = float(h), float(l)
    if verbose:
        print(f"\n===== HIGH/LOW {key} split (lag={lag}): gain in HIGH-dose "
              f"halves vs LOW-dose halves")
        print(f"{'seq':22s} {'dose_hi':>7s} {'dose_lo':>7s}  " +
              "".join(f"{a + '_hi':>9s}" for a in (CELL_ARM, "off")) +
              "".join(f"{a + '_lo':>9s}" for a in (CELL_ARM, "off")))
        for t in rows:
            print(f"{t['seq']:22s} {t['dose_hi']:7.2f} {t['dose_lo']:7.2f}  " +
                  "".join(f"{t['m'][a][0]:9.4f}" for a in (CELL_ARM, "off")) +
                  "".join(f"{t['m'][a][1]:9.4f}" for a in (CELL_ARM, "off")))
        for name, _, _ in PAIRS:
            d_hi = np.array(out[name]["hi"])
            d_lo = np.array(out[name]["lo"])
            mean, p = out[name]["hi-lo"]
            print(f"  {name:14s} HIGH {d_hi.mean():+.4f} ({(d_hi > 0).sum()}/{len(d_hi)})  "
                  f"LOW {d_lo.mean():+.4f} ({(d_lo > 0).sum()}/{len(d_lo)})  "
                  f"interaction {mean:+.4f} p={p:.3f}")
    return rows, out


def cells(res, resp_min=0.2, boot=600, seed=0):
    """Within-sequence 2x2 cells: speed (lower 4 quintiles / top quintile) x
    accel (below/above the sequence median); gain vs off for every arm."""
    keys = [(s, a) for s in ("lo", "hi") for a in ("steady", "trans")]
    acc = {k: {arm: np.zeros(4) for arm in ARMS} for k in keys}
    per, rs = [], []
    for r in res:
        v, rp = dose(r, "speed")
        ac, _ = dose(r, "accel")
        ok = np.isfinite(v) & np.isfinite(ac) & (rp >= resp_min)
        idx = np.flatnonzero(ok)
        if len(idx) < 100:
            continue
        rv = np.argsort(np.argsort(v[idx])) / max(1, len(idx) - 1)
        ra = np.argsort(np.argsort(ac[idx])) / max(1, len(idx) - 1)
        rs.append(_spearman(rv, ra))
        s_key = np.where(rv >= 0.8, "hi", "lo")
        a_key = np.where(ra >= 0.5, "trans", "steady")
        pc = {k: {arm: np.zeros(4) for arm in ARMS} for k in keys}
        for arm in ARMS:
            e = ev(r, arm)[idx]
            for k in keys:
                c = e[(s_key == k[0]) & (a_key == k[1]), 1:5].sum(0)
                acc[k][arm] += c
                pc[k][arm] += c
        per.append(pc)
    rng = np.random.default_rng(seed)
    print(f"\n===== SPEED x ACCEL cells (within-seq): MOTA off | gain vs off "
          f"[* = sequence-bootstrap 95% CI excludes 0]; rank corr(speed, accel) "
          f"mean {np.nanmean(rs):.2f}; seqs={len(per)}")
    out = {}
    for k in keys:
        line = (f"  speed={k[0]:2s} accel={k[1]:6s} nGT {int(acc[k]['off'][3]):6d}  "
                f"off {mota(acc[k]['off']):.4f} | ")
        out[str(k)] = {"nGT": float(acc[k]["off"][3]), "gain": {}}
        for arm in ARMS:
            if arm == "off":
                continue
            bs = []
            for _ in range(boot):
                pick = rng.integers(0, len(per), len(per))
                bs.append(mota(sum(per[i][k][arm] for i in pick))
                           - mota(sum(per[i][k]["off"] for i in pick)))
            lo, hi = np.percentile(bs, [2.5, 97.5])
            g = mota(acc[k][arm]) - mota(acc[k]["off"])
            out[str(k)]["gain"][arm] = (float(g), float(lo), float(hi))
            line += f"{arm} {g:+.4f}{'*' if (lo > 0 or hi < 0) else ' '} "
        print(line)
    return out


def figure(tab, rows, extra_rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.5))
    ax = axes[0]
    t = tab
    nb = len(t["nGT"])
    xs = np.arange(nb)
    colors = {"off": "#444444", "naive": "#1f77b4", "gated": "#d62728",
              "oracle": "#2ca02c", "sof192": "#d62728", "sof640": "#ff7f0e",
              "siftH": "#9467bd", "siftE": "#8c564b", "pc256": "#17becf"}
    show = [a for a in ARMS if a in colors or a in ("off", CELL_ARM)]
    for arm in show:
        ls = "--" if arm == "off" else "-"
        ax.plot(xs, [t["mota"][k][arm] for k in range(nb)], color=colors.get(arm, "#777777"),
                ls=ls, marker="o", ms=3, lw=1.8 if arm in ("off", CELL_ARM) else 1.0,
                alpha=1.0 if arm in ("off", CELL_ARM) else 0.7, label=arm)
    pair = f"{CELL_ARM}-off"
    if pair in t["delta"][0]:
        off = np.array([t["mota"][k]["off"] for k in range(nb)])
        ax.fill_between(xs, off + np.array([t["delta"][k][pair][1] for k in range(nb)]),
                        off + np.array([t["delta"][k][pair][2] for k in range(nb)]),
                        color=colors.get(CELL_ARM, "#d62728"), alpha=0.12, lw=0,
                        label=f"{pair}, 95% CI")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{d:.2f}" for d in t["dose"]], fontsize=8)
    ax.set_xlabel("within-sequence ego-speed quintile\n(bin mean, px/frame)", fontsize=9)
    ax.set_ylabel("MOTA (pooled)", fontsize=9)
    ax.grid(alpha=0.3)
    ax.set_title("(a) CMC arms vs. ego dose", fontsize=9.5)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=6.5, frameon=False, loc="lower left", ncol=2)

    ax = axes[1]
    pair = f"{CELL_ARM}-off"
    if extra_rows:
        ex = np.array([r["dose_hi"] for r in extra_rows])
        ey = np.array([r.get(f"gain_hi_{pair}", np.nan) for r in extra_rows])
        ok = np.isfinite(ex) & np.isfinite(ey) & (ex > 0)
        if ok.any():
            ax.scatter(ex[ok], ey[ok], s=14, c="#bbbbbb",
                       label="supplementary sets", zorder=1)
    vx = np.array([r["dose_hi"] for r in rows])
    vy = np.array([r[f"gain_hi_{pair}"] for r in rows])
    ok = np.isfinite(vx) & np.isfinite(vy) & (vx > 0)
    ax.scatter(vx[ok], vy[ok], s=34, c="#d62728", edgecolor="k", lw=0.4,
               label="val split", zorder=3)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xscale("log")
    ax.set_xlabel("ego speed in the high-dose half (px/frame, log)", fontsize=9)
    ax.set_ylabel(f"MOTA gain ({pair})", fontsize=9)
    ax.grid(alpha=0.3, which="both")
    ax.set_title("(b) per-sequence gain under high ego dose", fontsize=9.5)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    print("saved", path)


def configure(res_list, ref):
    """Set the module globals for one result set; return the previous ones."""
    global ARMS, PAIRS, CELL_ARM
    old = ARMS, PAIRS, CELL_ARM
    ARMS = tuple(res_list[0]["arms"].keys())
    pairs = [(f"{a}-off", a, "off") for a in ARMS if a != "off"]
    if ref in ARMS:
        pairs += [(f"{a}-{ref}", a, ref)
                  for a in ARMS if a not in ("off", ref)]
    PAIRS = tuple(pairs)
    CELL_ARM = ref if ref in ARMS else ARMS[-1]
    return old


def main():
    global ARMS, PAIRS, CELL_ARM          # restored after each extra set
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="/data/work/e5_v2")
    ap.add_argument("--extra-dirs", default="", help="comma-separated")
    ap.add_argument("--ref", default="gated",
                    help="reference arm for paired tests, cells and figure")
    ap.add_argument("--out", default="/data/work/expE5_v2_dose.json")
    ap.add_argument("--fig", default="/data/work/figs/expE5_dose.png")
    ap.add_argument("--nb", type=int, default=5)
    ap.add_argument("--resp-min", type=float, default=0.2)
    ap.add_argument("--lag", type=int, default=1)
    ap.add_argument("--no-sens", action="store_true")
    ap.add_argument("--no-fig", action="store_true")
    args = ap.parse_args()
    res = load(args.dir)
    configure(res, args.ref)
    print(f"arms {ARMS}\nref {CELL_ARM}; pairs {[p[0] for p in PAIRS]}")
    set_summary(res, "primary")
    hits = det_hits(res)
    out, rows, extra = {}, None, []
    for key in ("speed", "accel"):
        out[key] = bins_table(res, key, nb=args.nb, lag=args.lag,
                              resp_min=args.resp_min, hits=hits)
        rows, out[key + "_hl"] = high_low(res, key, lag=args.lag,
                                          resp_min=args.resp_min,
                                          verbose=(key == "speed"))
    out["cells"] = cells(res, resp_min=args.resp_min)
    for d in [x for x in args.extra_dirs.split(",") if x]:
        r2 = load(d)
        old = configure(r2, args.ref)
        set_summary(r2, d)
        out[f"extra_{d}"] = bins_table(r2, "speed", nb=args.nb, lag=args.lag,
                                       resp_min=args.resp_min, boot=300)
        rows2, out[f"extra_{d}_hl"] = high_low(r2, "speed", lag=args.lag,
                                               resp_min=args.resp_min,
                                               verbose=False)
        high_low(r2, "accel", lag=args.lag, resp_min=args.resp_min,
                 verbose=False)
        ARMS, PAIRS, CELL_ARM = old
        extra += rows2
    if not args.no_sens:
        print("\n===== sensitivity: lag / response floor (gain vs off per bin)")
        for key in ("speed", "accel"):
            for lag in (1, 3, 5):
                for rm in (0.0, 0.2, 0.5):
                    t = bins_table(res, key, nb=args.nb, lag=lag, resp_min=rm,
                                   boot=100, verbose=False)
                    print(f"  {key:5s} lag={lag} resp>={rm} {CELL_ARM}: " + " ".join(
                        f"{t['delta'][k][f'{CELL_ARM}-off'][0]:+.4f}"
                        for k in range(args.nb)))
    out["hl_rows"], out["extra_rows"] = rows, extra
    json.dump(out, open(args.out, "w"))
    print("saved", args.out)
    if not args.no_fig:
        try:
            figure(out["speed"], rows, extra, args.fig)
        except Exception as e:
            print("figure failed:", repr(e))


if __name__ == "__main__":
    main()
