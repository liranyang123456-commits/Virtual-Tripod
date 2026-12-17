#!/usr/bin/env python3
"""Sanity check of a bench_reid.py embedding cache on one sequence.

Matches detections (conf >= 0.5) to ground truth by IoU >= 0.5 and compares
the cosine similarity of embeddings of the same identity in frames t and
t+1 with that of different identities of the same class in the same frame
pair. Weights that failed to load give similar distributions."""
import argparse

import numpy as np

import bench_data
from bench_prep import cache_dir, load_dets
from bench_reid import emb_path, load_embs


def iou(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--det-tag", required=True)
    ap.add_argument("--tag", default="osnet025")
    ap.add_argument("--seq", required=True)
    a = ap.parse_args()
    seq = [s for s in bench_data.load(a.dataset, a.split)
           if s.name == a.seq][0]
    dets = load_dets(cache_dir(a.dataset, a.split) / "det" / a.det_tag /
                     f"{a.seq}.npz")
    embs = load_embs(emb_path(a.dataset, a.split, a.det_tag, a.tag, a.seq),
                     dets)
    norms = np.concatenate([np.linalg.norm(e, axis=1) for e in embs if len(e)])
    ident = {}                       # t -> {gt id: (emb, cls)}
    for t in range(seq.T):
        g = seq.gt[seq.gt[:, 0] == t]
        d, e = dets[t], embs[t]
        keep = d[:, 4] >= 0.5
        d, e = d[keep], e[keep]
        if not len(g) or not len(d):
            continue
        m = iou(g[:, 2:6], d[:, :4])
        best = m.argmax(1)
        ok = m[np.arange(len(g)), best] >= 0.5
        ident[t] = {int(g[i, 1]): (e[best[i]], g[i, 6])
                    for i in np.flatnonzero(ok)}
    same, diff = [], []
    rng = np.random.default_rng(0)
    for t in sorted(ident):
        if t + 1 not in ident:
            continue
        A, B = ident[t], ident[t + 1]
        ids_b = list(B)
        for i, (ea, ca) in A.items():
            if i in B:
                same.append(float(ea @ B[i][0]))
            others = [j for j in ids_b if j != i and B[j][1] == ca]
            if others:
                j = others[rng.integers(len(others))]
                diff.append(float(ea @ B[j][0]))
    same, diff = np.array(same), np.array(diff)
    # AUC of same vs different (probability a same pair scores higher)
    s = np.sort(diff)
    auc = np.searchsorted(s, same, side="left").mean() / max(1, len(s))
    print(f"{a.seq}: norm {norms.mean():.3f}+-{norms.std():.3f}; "
          f"same-id cos {np.median(same):.3f} (n={len(same)}), "
          f"diff-id cos {np.median(diff):.3f} (n={len(diff)}), "
          f"AUC {auc:.3f}")


if __name__ == "__main__":
    main()
