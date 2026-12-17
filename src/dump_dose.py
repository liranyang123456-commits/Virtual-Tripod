#!/usr/bin/env python3
"""Per-sequence and per-bin dose statistics for the figures.

Writes {seq: {median, p90, mean_acc}} plus the mean dose of every
within-sequence speed quintile (same binning as bench_analyze.py)."""
import argparse
import json

import numpy as np

import bench_data
from bench_analyze import dose_of, seq_dose_stats, within_bins


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    names = [s.name for s in bench_data.load(a.dataset, a.split)]
    dose = dose_of(a.dataset, a.split, names)
    lab = {n: within_bins(dose[n][0], 5) for n in names}
    qmean = [float(np.nanmean(np.concatenate(
        [dose[n][0][lab[n] == k] for n in names]))) for k in range(5)]
    out = {"per_seq": seq_dose_stats(dose, names), "quintile_mean": qmean}
    json.dump(out, open(a.out, "w"), indent=1)
    print("quintile mean dose", np.round(qmean, 2).tolist())


if __name__ == "__main__":
    main()
