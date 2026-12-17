#!/usr/bin/env python3
"""Summarize the E5 robustness runs (train split / BYTE / det0.3)."""
import json
import sys

import numpy as np
from scipy.stats import wilcoxon

ARMS = ("off", "naive", "gated", "oracle")


def pooled(r, arm):
    fp = sum(x["arms"][arm]["m"]["num_false_positives"] for x in r)
    fn = sum(x["arms"][arm]["m"]["num_misses"] for x in r)
    sw = sum(x["arms"][arm]["m"]["num_switches"] for x in r)
    n = sum(x["arms"][arm]["m"]["num_objects"] for x in r)
    return 1 - (fp + fn + sw) / n, fp, fn, sw, n


def main(tag):
    path = f"/data/work/expE5_v2_results{tag}.json"
    r = json.load(open(path))["seqs"]
    print(f"\n===== {tag or 'val'}: n_seq={len(r)}")
    for arm in ARMS:
        m, fp, fn, sw, n = pooled(r, arm)
        idf = np.mean([x["arms"][arm]["m"]["idf1"] for x in r])
        print(f"  {arm:7s} MOTA_pool {m:.4f}  IDF1_mean {idf:.4f}  "
              f"FP {int(fp)} FN {int(fn)} IDSW {int(sw)} GT {int(n)}")
    for a, b in (("naive", "off"), ("gated", "off"), ("oracle", "off"),
                 ("gated", "naive"), ("oracle", "gated")):
        d = np.array([x["arms"][a]["m"]["mota"] - x["arms"][b]["m"]["mota"]
                      for x in r])
        di = np.array([x["arms"][a]["m"]["idf1"] - x["arms"][b]["m"]["idf1"]
                       for x in r])
        p = wilcoxon(d).pvalue if (d != 0).any() else 1.0
        print(f"  {a}-{b:7s} dMOTA {d.mean():+.4f} pos {int((d > 0).sum())}"
              f"/{len(d)} p={p:.3f}   dIDF1 {di.mean():+.4f}")


if __name__ == "__main__":
    for tag in (sys.argv[1:] or ["_train", "_val_byte", "_val_dt0.3"]):
        main(tag)
