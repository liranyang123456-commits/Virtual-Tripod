#!/usr/bin/env python3
"""Apply similarity-class CMC estimates as exact similarities (protocol fix).

BoxMOT's SOF and ORB estimators and our SIFT + partial-affine fit return a
similarity in their working resolution, but restoring it to full
resolution with unequal x/y resize factors (rounded working size) breaks
the exact equality that BoxMOT 26.0.0 uses to choose its closed-form
similarity state update; such warps then take the generic box-corner path,
which corrupts SORT-style (area, aspect) states. This script replaces the
warps of those arms by their nearest similarity (moving image corners by
< 0.04 px for 99% of UAVDT frames), keeps the originals in
cmc/<tag>/<arm>__boxmot/, and moves the tracking results of every changed
(arm, sequence) to <runs>/_boxmot_path/ so that bench_track.py recomputes
them. The <tracker>__sof results are first copied to <tracker>__sof_default
(BoxMOT-default path, kept for the code-path table).

  python bench_project_sim.py --dataset uavdt --split test \
      --det-tag v11l_1024 --runs bench_runs/uavdt_test_v11l
"""
import argparse
import shutil
from pathlib import Path

import numpy as np

import bench_data
from bench_prep import cache_dir
from bench_warp_variants import to_sim

SIM_ARMS = ("sof", "sof_blind", "sof_oracle", "orb", "sift_pa4",
            "sof_n0.05", "sof_n0.1", "sof_n0.25", "sof_n0.5", "sof_n1",
            "sof_n2", "sof_n4")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--det-tag", required=True)
    ap.add_argument("--runs", default="", help="comma list of run dirs")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    root = cache_dir(a.dataset, a.split) / "cmc" / a.det_tag
    names = [s.name for s in bench_data.load(a.dataset, a.split)]
    changed = {}
    for arm in SIM_ARMS:
        src, bak = root / arm, root / f"{arm}__boxmot"
        if not src.exists():
            continue
        if not bak.exists() and not a.dry_run:
            shutil.copytree(src, bak)
        orig_dir = bak if bak.exists() else src
        for n in names:
            W = np.load(orig_dir / f"{n}.npy")
            if np.abs(W[:, 2] - (0, 0, 1)).max() > 1e-9:
                raise SystemExit(f"{arm}/{n}: projective warp")
            V = to_sim(W)
            cur = np.load(src / f"{n}.npy")
            if np.abs(V - cur).max() > 1e-9:
                changed.setdefault(arm, []).append(n)
                if not a.dry_run:
                    np.save(src / f"{n}.npy", V)
        print(f"{arm}: {len(changed.get(arm, []))} of {len(names)} "
              f"sequences changed", flush=True)
    for runs in filter(None, a.runs.split(",")):
        runs = Path(runs)
        bak_root = runs / "_boxmot_path"
        for arm, seqs in changed.items():
            for d in sorted(runs.glob(f"*__{arm}*")):
                tail = d.name.split("__", 1)[1]
                # arm dirs: <arm> or <arm><suffix> with a non-arm suffix
                if tail != arm and not tail.startswith(arm + "_reid") \
                        and not tail.startswith(arm + "_buf"):
                    continue
                if arm in ("sof", "orb") and tail == arm:
                    keep = runs / f"{d.name.split('__')[0]}__{arm}_default"
                    if not keep.exists() and not a.dry_run:
                        shutil.copytree(d, keep)
                moved = 0
                for n in seqs:
                    for ext in (".pkl", ".txt"):
                        f = d / f"{n}{ext}"
                        if f.exists():
                            moved += 1
                            if not a.dry_run:
                                dst = bak_root / d.name
                                dst.mkdir(parents=True, exist_ok=True)
                                shutil.move(str(f), str(dst / f.name))
                s = d / "summary.json"
                if moved and s.exists() and not a.dry_run:
                    dst = bak_root / d.name
                    dst.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(s), str(dst / "summary.json"))
                if moved:
                    print(f"  {runs.name}/{d.name}: {moved // 2} sequences "
                          f"to recompute", flush=True)


if __name__ == "__main__":
    main()
