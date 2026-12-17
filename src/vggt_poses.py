#!/usr/bin/env python3
"""Decode VGGT dump -> per-view w2c poses json (run on 30599 venv)."""
import argparse
import json
import sys

import numpy as np
import torch

sys.path.insert(0, "/data/egomatch_work/repos/vggt")
from vggt.utils.pose_enc import pose_encoding_to_extri_intri  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    d = torch.load(args.dump, map_location="cpu", weights_only=False)
    hw = tuple(d["hw"])
    extri, _ = pose_encoding_to_extri_intri(d["pose_enc"].float(),
                                            image_size_hw=hw)
    out = {"hw": list(hw), "views": []}
    E = extri[0]                       # (S,3,4) w2c (OpenCV, per conv tests)
    for i, f in enumerate(d["files"]):
        out["views"].append({"file": f, "R": E[i, :, :3].tolist(),
                             "t": E[i, :, 3].tolist()})
    json.dump(out, open(args.out, "w"))
    print(f"wrote {len(out['views'])} poses -> {args.out}")


if __name__ == "__main__":
    main()
