#!/usr/bin/env python3
"""Appearance-embedding cache for the standard-protocol benchmark.

For every cached detection row (bench_prep.py det/<det_tag>/<seq>.npz) this
computes one L2-normalised ReID embedding with BoxMOT's own backend
(`get_features`: crop, resize to 256x128, ImageNet normalisation, forward,
L2 norm), the same path the trackers use when they generate embeddings
themselves. Rows keep the order of the detection cache, so bench_track.py
can hand them to the trackers through `update(..., embs=...)`.

Output: emb/<det_tag>/<tag>/<seq>.npy  float16 [N_rows, D]
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np

import bench_data
from bench_prep import cache_dir, load_dets


def emb_path(dataset, split, det_tag, tag, name):
    return cache_dir(dataset, split) / "emb" / det_tag / tag / f"{name}.npy"


def load_embs(path, dets):
    """Per-frame float32 embeddings aligned with load_dets() output."""
    e = np.load(path)
    lens = [len(d) for d in dets]
    if len(e) != sum(lens):
        raise RuntimeError(f"{path}: {len(e)} embeddings for {sum(lens)} "
                           f"detections")
    return [p.astype(np.float32) for p in np.split(e, np.cumsum(lens)[:-1])]


def _features(backend, crops_rgb, torch):
    """BoxMOT get_features() on prepared RGB crops, batched: one host-to-
    device copy per batch instead of one per crop; same normalisation,
    forward and L2 norm."""
    dev = backend.device
    dtype = torch.float16 if backend.half else torch.float32
    x = torch.from_numpy(np.stack(crops_rgb)).to(dev)
    x = x.permute(0, 3, 1, 2).to(dtype)
    x.div_(255.0).sub_(backend.mean_array.to(dev, dtype)).div_(
        backend.std_array.to(dev, dtype))
    with torch.inference_mode():
        f = backend.inference_postprocess(
            backend.forward(backend.inference_preprocess(x)))
    f = np.asarray(f, np.float32)
    f = np.where(np.isfinite(f), f, 0.0)
    n = np.linalg.norm(f, axis=-1, keepdims=True)
    return f / np.where(n > 1e-12, n, 1.0)


def _job(args):
    dataset, split, det_tag, tag, weights, device, half, name = args
    import cv2
    import torch
    from boxmot.reid.core.crops import extract_crops
    from boxmot.reid.core.runtime import ReID
    out = emb_path(dataset, split, det_tag, tag, name)
    if out.exists():
        return name, "cached"
    torch.set_num_threads(2)
    t0 = time.time()
    seq = [s for s in bench_data.load(dataset, split) if s.name == name][0]
    dets = load_dets(cache_dir(dataset, split) / "det" / det_tag /
                     f"{name}.npz")
    backend = ReID(weights=weights, device=torch.device(device),
                   half=half).model
    shape = tuple(backend.input_shape)
    feats, pending = [], []

    def flush():
        if pending:
            feats.append(_features(backend, pending, torch))
            pending.clear()

    checked, err = False, float("nan")
    with ThreadPoolExecutor(4) as ex:
        for t, img in enumerate(ex.map(cv2.imread, seq.frames)):
            d = dets[t]
            if len(d) == 0:
                continue
            boxes = d[:, :4].astype(np.float32)
            crops = [np.zeros((*shape, 3), np.uint8) if c.size == 0 else c
                     for c in extract_crops(boxes, img, shape)]
            rgb = [cv2.cvtColor(backend.preprocess_fn(c, shape),
                                cv2.COLOR_BGR2RGB) for c in crops]
            if not checked:            # equivalence with BoxMOT's own path
                ref = np.asarray(backend.get_features(boxes, img), np.float32)
                mine = _features(backend, rgb, torch)
                err = float(np.abs(ref - mine).max())
                if err > 2e-2:
                    raise RuntimeError(f"{name}: batched features differ from "
                                       f"get_features by {err:.4f}")
                checked = True
            pending.extend(rgb)
            if len(pending) >= 1024:
                flush()
    flush()
    e = (np.concatenate(feats, 0) if feats else
         np.zeros((0, 512), np.float32)).astype(np.float16)
    if len(e) != sum(len(d) for d in dets):
        raise RuntimeError(f"{name}: {len(e)} embeddings for "
                           f"{sum(len(d) for d in dets)} detections")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, e)
    return name, (f"{len(e)} rows, dim {e.shape[1]}, check err {err:.1e}, "
                  f"{time.time() - t0:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--det-tag", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--tag", default="osnet025")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    names = [s.name for s in bench_data.load(a.dataset, a.split)]
    if a.only:
        names = [n for n in names if n in a.only.split(",")]
    jobs = [(a.dataset, a.split, a.det_tag, a.tag, a.weights, a.device,
             a.half, n) for n in names]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        for name, msg in ex.map(_job, jobs):
            print(f"[{name}] {msg}", flush=True)
    print(f"REID_DONE {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
