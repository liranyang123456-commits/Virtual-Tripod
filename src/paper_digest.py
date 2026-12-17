#!/usr/bin/env python3
"""Print every tracking number the paper's text cites, from the run dirs.

  python paper_digest.py > digest.txt
"""
import json
import os

import numpy as np
from scipy.stats import wilcoxon

R = "/data/ego_uav/bench_runs"
VD, V8, UA = (f"{R}/visdrone_test-dev_v11l", f"{R}/visdrone_test-dev_v8n",
              f"{R}/uavdt_test_v11l")
T6 = ("bytetrack", "ocsort", "botsort", "deepocsort", "hybridsort",
      "boosttrack")
F = ("HOTA", "DetA", "AssA", "MOTA", "IDF1")


def S(run, arm, key):
    p = f"{run}/{arm}/summary.json"
    if not os.path.exists(p):
        return None
    s = json.load(open(p))
    return s[key] if key in s else s["ca"]


def paired(a, r, f="HOTA"):
    ns = sorted(set(a["per_seq"]) & set(r["per_seq"]))
    d = np.array([a["per_seq"][n][f] - r["per_seq"][n][f] for n in ns])
    p = wilcoxon(d).pvalue if (d != 0).any() else 1.0
    return int((d > 0).sum()), len(ns), float(p), d


def gains(run, key, arm="sof", ref="off", trackers=T6):
    print(f"--- gains {os.path.basename(run)} {arm} vs {ref}")
    rows = {}
    for t in trackers:
        a, r = S(run, f"{t}__{arm}", key), S(run, f"{t}__{ref}", key)
        if not (a and r):
            print(f"  {t}: missing")
            continue
        da, dr = a["det"], r["det"]
        pos, n, p, _ = paired(a, r)
        row = {f: 100 * (da[f] - dr[f]) for f in F}
        row["IDSW%"] = 100 * (da["IDSW"] - dr["IDSW"]) / max(1, dr["IDSW"])
        row.update(pos=pos, n=n, p=p, ref=100 * dr["HOTA"],
                   arm=100 * da["HOTA"], idsw=(dr["IDSW"], da["IDSW"]))
        rows[t] = row
        print(f"  {t:11s} HOTA {row['ref']:.1f}->{row['arm']:.1f} "
              + " ".join(f"d{f} {row[f]:+.1f}" for f in F)
              + f" IDSW {row['idsw'][0]}->{row['idsw'][1]} "
              f"({row['IDSW%']:+.0f}%) n+ {pos}/{n} p {p:.4f}")
    for f in F + ("IDSW%",):
        v = {t: r[f] for t, r in rows.items()}
        lo, hi = min(v, key=v.get), max(v, key=v.get)
        print(f"  range d{f}: {v[lo]:+.1f} ({lo}) .. {v[hi]:+.1f} ({hi})")
    print(f"  n+ range {min(r['pos'] for r in rows.values())}.."
          f"{max(r['pos'] for r in rows.values())}, max p "
          f"{max(r['p'] for r in rows.values()):.4f}")
    return rows


def table_row(run, key, t, arms):
    out = []
    for a in arms:
        s = S(run, f"{t}__{a}", key)
        out.append("--" if s is None else f"{100 * s['det']['HOTA']:.2f}")
    return " ".join(f"{a}={v}" for a, v in zip(arms, out))


def an(run, t, kind="cmc", arm=None):
    p = f"{run}/an_{t}_{kind}.json"
    if not os.path.exists(p):
        return None
    j = json.load(open(p))["arms"]
    return j[arm or f"{t}__sof"] if (arm or f"{t}__sof") in j else None


def dose_block(run, label):
    print(f"--- dose analyses {label}")
    a = an(run, "bytetrack")
    if a is None:
        print("  missing")
        return
    i = a["idsw_speed"]
    print("  bytetrack IDSW/1k ref", np.round(i["idsw_ref"], 1).tolist(),
          "cmc", np.round(i["idsw_arm"], 1).tolist(), "top red.",
          round(i["reduction"][-1], 1), "CI", round(i["ci_lo"][-1], 1),
          round(i["ci_hi"][-1], 1), "pct",
          round(100 * (1 - i["idsw_arm"][-1] / i["idsw_ref"][-1])))
    d = a["dose_speed"]
    print("  MOTA gain per quintile", np.round(100 * np.array(d["gain"]), 1).tolist(),
          "top CI", round(100 * d["ci_lo"][-1], 1), round(100 * d["ci_hi"][-1], 1))
    q = a["dose_quadrant"]
    print("  quadrant gains", np.round(100 * np.array(q["gain"]), 1).tolist(),
          "CI last", round(100 * q["ci_lo"][-1], 1), round(100 * q["ci_hi"][-1], 1),
          "ref MOTA", np.round(100 * np.array(q["mota_ref"]), 1).tolist())
    h = a["half_interaction"]
    print(f"  half interaction {h['pos']}/{h['n']} mean {100 * h['mean']:+.1f} "
          f"p {h['wilcoxon_p']:.4f}")
    sl = a["seq_level"]
    print("  seq level", {k: (round(v["rho"], 2), round(v["p"], 4))
                          for k, v in sl.items() if k != "gains" and "HOTA" in k})
    for t in T6[1:]:
        b = an(run, t)
        if b is None:
            continue
        i = b["idsw_speed"]
        h = b["half_interaction"]
        sl = b["seq_level"]["HOTA~median"]
        print(f"  {t:11s} top-quintile IDSW reduction "
              f"{100 * (1 - i['idsw_arm'][-1] / i['idsw_ref'][-1]):.0f}%; half "
              f"{h['pos']}/{h['n']} p {h['wilcoxon_p']:.4f}; rho(median) "
              f"{sl['rho']:.2f} p {sl['p']:.4f}")


def noise(run, key, label):
    print(f"--- noise {label}")
    for t in ("bytetrack", "ocsort"):
        r = S(run, f"{t}__sof", key)
        off = S(run, f"{t}__off", key)
        if r is None:
            continue
        line = [f"{t}: sof {100 * r['det']['HOTA']:.2f} (IDSW {r['det']['IDSW']}) "
                f"off {100 * off['det']['HOTA']:.2f}"]
        for s in ("0.05", "0.1", "0.25", "0.5", "1", "2", "4"):
            a = S(run, f"{t}__sof_n{s}", key)
            if a is None:
                continue
            pos, n, p, d = paired(a, r)
            line.append(f"  n{s}: {100 * a['det']['HOTA']:.2f} "
                        f"d {100 * (a['det']['HOTA'] - r['det']['HOTA']):+.2f} "
                        f"p {p:.3f} worse {int((d < 0).sum())}/{n} IDSW {a['det']['IDSW']}")
        print("\n".join(line))


def main():
    gains(VD, "cw")
    gains(UA, "ca")
    gains(V8, "cw")
    print("--- ladder (HOTA)")
    arms = ("off", "sof", "sof_blind", "sof_oracle", "ecc", "orb", "pc",
            "sift_pa4", "sift_aff6", "sift_h8", "sof_default", "orb_default",
            "sof_eps", "sift_aff6_sim")
    for run, key in ((VD, "cw"), (V8, "cw"), (UA, "ca")):
        print(" ", os.path.basename(run))
        for t in T6:
            print(f"   {t:11s}", table_row(run, key, t, arms))
    for run, key in ((VD, "cw"), (V8, "cw")):
        print("  similarity-class spread (sof, ecc, pc, sift_pa4) per tracker:",
              os.path.basename(run))
        for t in T6:
            v = [S(run, f"{t}__{a}", key) for a in ("sof", "ecc", "pc", "sift_pa4")]
            v = [100 * x["det"]["HOTA"] for x in v if x]
            print(f"   {t:11s} spread {max(v) - min(v):.2f}")
    dose_block(VD, "VisDrone test-dev YOLO11l")
    dose_block(UA, "UAVDT test")
    noise(VD, "cw", "VisDrone YOLO11l")
    noise(V8, "cw", "VisDrone YOLOv8n")
    noise(UA, "ca", "UAVDT")
    print("--- reid (VisDrone)")
    for t in ("botsort", "deepocsort", "hybridsort", "boosttrack"):
        r0, a0 = S(VD, f"{t}__off", "cw"), S(VD, f"{t}__sof", "cw")
        r1, a1 = S(VD, f"{t}__off_reid", "cw"), S(VD, f"{t}__sof_reid", "cw")
        if not all((r0, a0, r1, a1)):
            print(" ", t, "missing")
            continue
        g0 = {n: a0["per_seq"][n]["HOTA"] - r0["per_seq"][n]["HOTA"] for n in a0["per_seq"]}
        g1 = {n: a1["per_seq"][n]["HOTA"] - r1["per_seq"][n]["HOTA"] for n in a1["per_seq"]}
        ns = sorted(set(g0) & set(g1))
        d = np.array([g1[n] - g0[n] for n in ns])
        p = wilcoxon(d).pvalue if (d != 0).any() else 1.0
        pos1, n1, p1, _ = paired(a1, r1)
        print(f"  {t:11s} none {100 * r0['det']['HOTA']:.1f} -> reid "
              f"{100 * r1['det']['HOTA']:.1f}; CMC gain {100 * (a0['det']['HOTA'] - r0['det']['HOTA']):+.1f}"
              f" vs with reid {100 * (a1['det']['HOTA'] - r1['det']['HOTA']):+.1f} "
              f"(reid arm n+ {pos1}/{n1} p {p1:.4f}); diff of gains mean "
              f"{100 * d.mean():+.2f}, {int((d < 0).sum())}/{len(d)} smaller, p {p:.3f}; "
              f"best combo {100 * a1['det']['HOTA']:.1f}")
    print("--- subsampling")
    for k in (1, 2, 3, 4):
        run = VD if k == 1 else f"{R}/visdrone_test-dev_s{k}_v11l"
        print(f"  k={k}", " ".join(
            f"{t}:{table_row(run, 'cw', t, ('off', 'sof', 'pc'))}" for t in T6))
    print("--- gating (ByteTrack HOTA)")
    for run in (VD, V8):
        print(" ", os.path.basename(run), table_row(run, "cw", "bytetrack",
                                                    ("sof_blind", "sof", "sof_oracle")))


if __name__ == "__main__":
    main()
