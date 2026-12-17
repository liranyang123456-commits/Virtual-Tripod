#!/usr/bin/env python3
"""Stage A: VGGT inference on a VisDrone sequence -> dump raw predictions.

Defensive: introspects output keys, saves all CPU tensors, prints summary.
Run after weights are in /data/models/VGGT-1B and repo cloned to /data/work/vggt.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/data/work/vggt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-views", type=int, default=64)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--resize", type=int, default=518)
    ap.add_argument("--repo-path", default="/data/work/vggt")
    ap.add_argument("--weights-dir", default="/data/models/VGGT-1B")
    args = ap.parse_args()

    sys.path.insert(0, args.repo_path)
    from vggt.models.vggt import VGGT

    files = sorted(Path(args.seq_dir).glob("*.jpg"))
    idxs = list(range(0, len(files), args.stride))[:args.max_views]
    sel = [files[i] for i in idxs]
    print(f"sequence: {args.seq_dir} -> {len(sel)} views")

    # build normalized image tensor (S,3,H,W) - ImageNet stats, VGGT convention
    import cv2
    imgs = []
    for f in sel:
        im = cv2.imread(str(f))
        h, w = im.shape[:2]
        s = args.resize / max(h, w)
        im = cv2.resize(im, (int(w * s) // 14 * 14, int(h * s) // 14 * 14))
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        imgs.append(im)
    # VGGT expects pixels in [0, 1]; its aggregator applies the ImageNet
    # mean/std itself. v1 of this script normalised here as well (double
    # normalisation), which raised the relative-rotation error on Mid-Air
    # from 0.16-0.43 deg to 3.8-38 deg (vggt_midair_val2.py, 2026-12-15).
    arr = np.stack(imgs).astype(np.float32) / 255.0
    x = torch.from_numpy(arr).permute(0, 3, 1, 2).cuda()

    model = VGGT()
    ckpt = torch.load(str(Path(args.weights_dir) / "model.pt"),
                      map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "model" in ckpt:
        ckpt = ckpt["model"]
    if any(k.startswith("model.") for k in ckpt):
        ckpt = {k[len("model."):]: v for k, v in ckpt.items()}
    missing, unexpected = model.load_state_dict(ckpt, strict=False)
    print(f"ckpt loaded: missing={len(missing)} unexpected={len(unexpected)}")
    model.eval().to("cuda")
    with torch.no_grad():
        pred = model(x)

    out = {"files": [str(f) for f in sel],
           "hw": list(imgs[0].shape[:2])}
    for k, v in pred.items():
        if torch.is_tensor(v):
            out[k] = v.detach().cpu()
            print(f"{k}: {tuple(v.shape)} {v.dtype}")
        else:
            print(f"{k}: <non-tensor {type(v)}>")
    torch.save(out, args.out)
    print("saved ->", args.out)


if __name__ == "__main__":
    main()
