#!/usr/bin/env python3
"""Analysis of bench_track.py runs: tables, paired tests, dose bins.

  python3 bench_analyze.py --dataset visdrone --split val \
      --runs /data/work/bench_runs/visdrone_val_v8n --ref bytetrack__off \
      --arms bytetrack__off,bytetrack__sof,... [--key cw] [--out x.json]

Per arm: combined (det-averaged and class-averaged) HOTA / AssA / DetA /
MOTA / IDF1 / IDSW; paired per-sequence differences to --ref (Wilcoxon,
sequence-bootstrap CI); dose-binned MOTA from TrackEval per-frame events,
with frames ranked by measured ego dose WITHIN each sequence (quintiles),
plus speed x acceleration cells (within-sequence medians).
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np

import bench_data
import bench_eval
from bench_prep import cache_dir

RNG = np.random.default_rng(0)


def load_arm(run_dir, arm, names, key):
    per = {}
    for n in names:
        p = Path(run_dir) / arm / f"{n}.pkl"
        if p.exists():
            with open(p, "rb") as f:
                r = pickle.load(f)
            if r.get(key) is not None:
                per[n] = r[key]
    return per


def frame_ev(per):
    return {n: bench_eval.frame_events(r) for n, r in per.items()}


def dose_of(dataset, split, names):
    out = {}
    for n in names:
        z = np.load(cache_dir(dataset, split) / "dose" / f"{n}.npz")
        v = np.hypot(z["vx"], z["vy"])
        v[0] = np.nan
        a = np.abs(np.diff(np.nan_to_num(v), prepend=0.0))
        a[:2] = np.nan
        out[n] = (v, a)
    return out


def within_bins(x, nb):
    """Within-sequence rank bins (0..nb-1); NaN -> -1."""
    b = np.full(len(x), -1)
    ok = np.isfinite(x)
    if ok.sum() < nb:
        return b
    r = np.argsort(np.argsort(x[ok], kind="stable"), kind="stable")
    b[ok] = (r * nb // ok.sum()).astype(int)
    return b


def mota(ev):
    tp, fn, fp, sw, ng = ev
    return 1 - (fn + fp + sw) / max(1, ng)


def binned(evs, labels, nb, seqs):
    """Pooled per-bin event sums over the given sequences."""
    acc = np.zeros((nb, 5))
    for n in seqs:
        e, b = evs[n], labels[n]
        for k in range(nb):
            acc[k] += e[b == k].sum(0)
    return acc


def dose_table(evA, evR, labels, nb, names, n_boot=2000):
    """MOTA per bin for arm A and reference R, gain with bootstrap CI."""
    A = binned(evA, labels, nb, names)
    R = binned(evR, labels, nb, names)
    gain = np.array([mota(A[k]) - mota(R[k]) for k in range(nb)])
    boots = np.zeros((n_boot, nb))
    names = list(names)
    for i in range(n_boot):
        s = [names[j] for j in RNG.integers(0, len(names), len(names))]
        a, r = binned(evA, labels, nb, s), binned(evR, labels, nb, s)
        boots[i] = [mota(a[k]) - mota(r[k]) for k in range(nb)]
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    return {"mota_arm": [mota(A[k]) for k in range(nb)],
            "mota_ref": [mota(R[k]) for k in range(nb)],
            "gain": gain.tolist(), "ci_lo": lo.tolist(), "ci_hi": hi.tolist(),
            "n_gt": A[:, 4].astype(int).tolist()}


def idsw_table(evA, evR, labels, nb, names, n_boot=1000):
    """ID switches per 1000 GT boxes per bin (arm, reference) and the
    reduction ref - arm with sequence-bootstrap CI."""
    def rate(acc, k):
        return 1000.0 * acc[k, 3] / max(1.0, acc[k, 4])
    A = binned(evA, labels, nb, names)
    R = binned(evR, labels, nb, names)
    red = np.array([rate(R, k) - rate(A, k) for k in range(nb)])
    names = list(names)
    boots = np.zeros((n_boot, nb))
    for i in range(n_boot):
        s = [names[j] for j in RNG.integers(0, len(names), len(names))]
        a, r = binned(evA, labels, nb, s), binned(evR, labels, nb, s)
        boots[i] = [rate(r, k) - rate(a, k) for k in range(nb)]
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    return {"idsw_arm": [rate(A, k) for k in range(nb)],
            "idsw_ref": [rate(R, k) for k in range(nb)],
            "reduction": red.tolist(), "ci_lo": lo.tolist(),
            "ci_hi": hi.tolist()}


def seq_dose_stats(dose, names):
    out = {}
    for n in names:
        v, a = dose[n]
        out[n] = {"median": float(np.nanmedian(v)),
                  "p90": float(np.nanpercentile(v, 90)),
                  "mean_acc": float(np.nanmean(a))}
    return out


def seq_level(perA, perR, dstats, names):
    """Spearman correlation across sequences between dose statistics and
    per-sequence gains (arm - ref)."""
    from scipy.stats import spearmanr
    g = {f: [] for f in ("HOTA", "AssA", "IDF1", "MOTA")}
    for n in names:
        a = bench_eval.summary(bench_eval.combine({n: perA[n]}, "det"))
        r = bench_eval.summary(bench_eval.combine({n: perR[n]}, "det"))
        for f in g:
            g[f].append(a[f] - r[f])
    out = {}
    for stat in ("median", "p90", "mean_acc"):
        x = [dstats[n][stat] for n in names]
        for f, y in g.items():
            rho, p = spearmanr(x, y)
            out[f"{f}~{stat}"] = {"rho": float(rho), "p": float(p)}
    out["gains"] = {f: dict(zip(names, map(float, y))) for f, y in g.items()}
    return out


def half_interaction(evA, evR, dose, names):
    """Per sequence: gain in the high-dose half minus the low-dose half."""
    d = []
    for n in names:
        v = dose[n][0]
        lab = within_bins(v, 2)
        g = []
        for k in (0, 1):
            m = lab == k
            g.append(mota(evA[n][m].sum(0)) - mota(evR[n][m].sum(0)))
        d.append(g[1] - g[0])
    d = np.array(d)
    out = {"mean": float(d.mean()), "median": float(np.median(d)),
           "pos": int((d > 0).sum()), "n": len(d)}
    try:
        from scipy.stats import wilcoxon
        if (d != 0).any():
            out["wilcoxon_p"] = float(wilcoxon(d).pvalue)
    except Exception:
        pass
    return out


def paired(perA, perR, names, field):
    a = np.array([bench_eval.summary(bench_eval.combine({n: perA[n]}, "det"))
                  [field] for n in names])
    r = np.array([bench_eval.summary(bench_eval.combine({n: perR[n]}, "det"))
                  [field] for n in names])
    d = a - r
    out = {"mean": float(d.mean()), "pos": int((d > 0).sum()),
           "neg": int((d < 0).sum()), "n": len(d)}
    try:
        from scipy.stats import wilcoxon
        if (d != 0).any():
            out["p"] = float(wilcoxon(d).pvalue)
    except Exception:
        pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--arms", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--key", default=None, help="cw or ca (default: cw, "
                    "ca for class-agnostic datasets)")
    ap.add_argument("--bins", type=int, default=5)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    seqs = bench_data.load(a.dataset, a.split)
    names = [s.name for s in seqs]
    key = a.key or ("ca" if seqs[0].agnostic else "cw")
    arms = a.arms.split(",")
    if a.ref not in arms:
        arms = [a.ref] + arms
    per = {arm: load_arm(a.runs, arm, names, key) for arm in arms}
    common = [n for n in names if all(n in per[arm] for arm in arms)]
    dose = dose_of(a.dataset, a.split, common)
    vlab = {n: within_bins(dose[n][0], a.bins) for n in common}
    # speed x acceleration quadrants (within-sequence medians)
    qlab = {}
    for n in common:
        v, acc = dose[n]
        q = np.full(len(v), -1)
        ok = np.isfinite(v) & np.isfinite(acc)
        if ok.sum() > 4:
            hv = v > np.nanmedian(v[ok])
            ha = acc > np.nanmedian(acc[ok])
            q[ok] = (hv[ok].astype(int) * 2 + ha[ok].astype(int))
        qlab[n] = q
    ev = {arm: frame_ev({n: per[arm][n] for n in common}) for arm in arms}
    dstats = seq_dose_stats(dose, common)
    report = {"dataset": a.dataset, "split": a.split, "key": key,
              "n_seq": len(common), "ref": a.ref, "arms": {}}
    hdr = (f"{'arm':28s} {'HOTA':>6s} {'AssA':>6s} {'DetA':>6s} "
           f"{'MOTA':>6s} {'IDF1':>6s} {'IDSW':>6s}  {'dMOTA':>7s} "
           f"{'p':>5s} {'dHOTA':>7s} {'p':>5s} {'dIDF1':>7s} {'p':>5s}")
    print(f"{a.dataset}/{a.split}  key={key}  sequences={len(common)}")
    print(hdr)
    for arm in arms:
        sub = {n: per[arm][n] for n in common}
        det = bench_eval.summary(bench_eval.combine(sub, "det"))
        cls = bench_eval.summary(bench_eval.combine(sub, "cls"))
        r = {"det": det, "cls": cls}
        if arm != a.ref:
            refsub = {n: per[a.ref][n] for n in common}
            r["paired"] = {f: paired(sub, refsub, common, f)
                           for f in ("MOTA", "HOTA", "IDF1", "AssA")}
            r["dose_speed"] = dose_table(ev[arm], ev[a.ref], vlab, a.bins,
                                         common)
            r["dose_quadrant"] = dose_table(ev[arm], ev[a.ref], qlab, 4,
                                            common)
            r["half_interaction"] = half_interaction(ev[arm], ev[a.ref],
                                                     dose, common)
            r["idsw_speed"] = idsw_table(ev[arm], ev[a.ref], vlab, a.bins,
                                         common)
            r["idsw_quadrant"] = idsw_table(ev[arm], ev[a.ref], qlab, 4,
                                            common)
            r["seq_level"] = seq_level(sub, refsub, dstats, common)
            pm, ph, pi = (r["paired"][f] for f in ("MOTA", "HOTA", "IDF1"))
            tail = (f"  {pm['mean']:+.4f} {pm.get('p', float('nan')):5.3f} "
                    f"{ph['mean']:+.4f} {ph.get('p', float('nan')):5.3f} "
                    f"{pi['mean']:+.4f} {pi.get('p', float('nan')):5.3f}")
        else:
            tail = ""
        report["arms"][arm] = r
        print(f"{arm:28s} {det['HOTA']:6.4f} {det['AssA']:6.4f} "
              f"{det['DetA']:6.4f} {det['MOTA']:6.4f} {det['IDF1']:6.4f} "
              f"{det['IDSW']:6d}{tail}")
    # dose summary of the reference: MOTA per within-sequence speed bin
    print("\nwithin-sequence speed quintiles: mean dose (px/frame)",
          [round(float(np.nanmean(np.concatenate(
              [dose[n][0][vlab[n] == k] for n in common]))), 2)
           for k in range(a.bins)])
    for arm in arms:
        if arm == a.ref:
            continue
        t = report["arms"][arm]["dose_speed"]
        q = report["arms"][arm]["dose_quadrant"]
        hi = report["arms"][arm]["half_interaction"]
        print(f"{arm:28s} gain/bin " + " ".join(
            f"{g:+.4f}" for g in t["gain"]) +
            f" | top-bin CI [{t['ci_lo'][-1]:+.4f},{t['ci_hi'][-1]:+.4f}]"
            f" | quad (lv-la,lv-ha,hv-la,hv-ha) " +
            " ".join(f"{g:+.4f}" for g in q["gain"]) +
            f" | hi-lo half {hi['mean']:+.4f} pos {hi['pos']}/{hi['n']}"
            f" p={hi.get('wilcoxon_p', float('nan')):.3f}")
        it = report["arms"][arm]["idsw_speed"]
        iq = report["arms"][arm]["idsw_quadrant"]
        sl = report["arms"][arm]["seq_level"]
        print(f"{'':28s} IDSW/1kGT ref " + " ".join(
            f"{x:5.1f}" for x in it["idsw_ref"]) + " | reduction " +
            " ".join(f"{x:+5.1f}" for x in it["reduction"]) +
            f" | top CI [{it['ci_lo'][-1]:+.1f},{it['ci_hi'][-1]:+.1f}]"
            f" | quad red " + " ".join(f"{x:+5.1f}" for x in iq["reduction"]))
        print(f"{'':28s} seq-level rho: " + " ".join(
            f"{k}={v['rho']:+.2f}(p{v['p']:.2f})" for k, v in sl.items()
            if k != "gains" and k.split("~")[0] in ("HOTA", "AssA")))
    ref_q = report["arms"][arms[1]]["dose_quadrant"]["mota_ref"] \
        if len(arms) > 1 else None
    if ref_q:
        print("reference MOTA per quadrant (lv-la, lv-ha, hv-la, hv-ha):",
              [round(x, 4) for x in ref_q])
    if a.out:
        with open(a.out, "w") as f:
            json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
