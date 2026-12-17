#!/usr/bin/env python3
"""Detection caches for the frame-subsampling (dose-intervention) study.

For split '<split>_s<k>' (bench_data.subsample: every k-th frame) the
detections are taken from the full-rate cache at the kept frames, so the
subsampled arms see exactly the detections of the full-rate arms at those
frames. Dose and CMC warps are then computed on the subsampled frames by
bench_prep.py as usual (its detection stage is skipped because the cache
exists).

  python bench_subsample.py --dataset visdrone --split test-dev \
      --det-tag v11l_1280 --ks 2,3,4
"""
import argparse

import bench_data
from bench_prep import cache_dir, load_dets, save_dets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--det-tag", required=True)
    ap.add_argument("--ks", default="2,3,4")
    a = ap.parse_args()
    base = cache_dir(a.dataset, a.split) / "det" / a.det_tag
    names = [s.name for s in bench_data.load(a.dataset, a.split)]
    for k in (int(x) for x in a.ks.split(",")):
        sub = {s.name: s for s in bench_data.load(a.dataset,
                                                 f"{a.split}_s{k}")}
        out = cache_dir(a.dataset, f"{a.split}_s{k}") / "det" / a.det_tag
        out.mkdir(parents=True, exist_ok=True)
        n_frames = 0
        for n in names:
            d = load_dets(base / f"{n}.npz")[::k]
            if len(d) != sub[n].T:
                raise RuntimeError(f"{n} k={k}: {len(d)} det frames for "
                                   f"{sub[n].T} frames")
            save_dets(out / f"{n}.npz", d)
            n_frames += len(d)
        print(f"k={k}: {len(names)} sequences, {n_frames} frames -> {out}")


if __name__ == "__main__":
    main()
