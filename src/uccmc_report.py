#!/usr/bin/env python3
"""Paired comparison of UC-CMC arms with SOF CMC (and no CMC).

Reads <run>/<tracker>__<arm>/summary.json (bench_track.py) and prints,
per tracker, detection-averaged HOTA / AssA / IDSW of every arm and the
per-sequence HOTA difference to the reference arm (default sof): mean,
sequences improved and two-sided Wilcoxon p. Writes <run>/uccmc_report.json.

  python3 uccmc_report.py --run bench_runs/visdrone_val_v11l_uc \
      --arms off,sof,uc_f,uc_fc,uc_fcb_k1,uc_fcb_k2,uc_fcb_k3 --key cw
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

TRACKERS = ["bytetrack", "ocsort", "botsort", "deepocsort", "hybridsort",
            "boosttrack"]


def load(run, tracker, arm, key):
    p = Path(run) / f"{tracker}__{arm}" / "summary.json"
    if not p.exists():
        return None
    s = json.loads(p.read_text())
    return s.get(key) or s.get("ca")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--arms", required=True)
    ap.add_argument("--ref", default="sof")
    ap.add_argument("--key", default="cw", help="cw (VisDrone) or ca (UAVDT)")
    ap.add_argument("--trackers", default=",".join(TRACKERS))
    ap.add_argument("--out", default="",
                    help="json path (default <run>/uccmc_report.json)")
    a = ap.parse_args()
    arms = a.arms.split(",")
    out = {}
    for t in a.trackers.split(","):
        ref = load(a.run, t, a.ref, a.key)
        if ref is None:
            print(f"{t}: no reference arm")
            continue
        out[t] = {}
        print(f"\n{t}")
        for arm in arms:
            s = load(a.run, t, arm, a.key)
            if s is None:
                print(f"  {arm:12s} missing")
                continue
            d = s["det"]
            row = {"HOTA": d["HOTA"], "AssA": d["AssA"], "DetA": d["DetA"],
                   "IDSW": d["IDSW"], "MOTA": d["MOTA"], "IDF1": d["IDF1"]}
            msg = ""
            if arm != a.ref:
                seqs = sorted(set(s["per_seq"]) & set(ref["per_seq"]))
                g = np.array([100 * (s["per_seq"][q]["HOTA"] -
                                     ref["per_seq"][q]["HOTA"]) for q in seqs])
                nz = g[np.abs(g) > 1e-9]
                p = float(wilcoxon(nz).pvalue) if len(nz) >= 2 else 1.0
                row.update(dHOTA_mean=float(g.mean()), n_pos=int((g > 0).sum()),
                           n_neg=int((g < 0).sum()), n=len(g), p=p)
                msg = (f"  d={g.mean():+.2f} ({int((g > 0).sum())}+/"
                       f"{int((g < 0).sum())}- of {len(g)}, p={p:.3f})")
            out[t][arm] = row
            print(f"  {arm:12s} HOTA {100 * d['HOTA']:.2f}  AssA "
                  f"{100 * d['AssA']:.2f}  IDSW {d['IDSW']:5d}{msg}")
    dst = Path(a.out) if a.out else Path(a.run) / "uccmc_report.json"
    dst.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
