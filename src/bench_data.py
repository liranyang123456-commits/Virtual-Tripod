#!/usr/bin/env python3
"""Dataset adapters for the standard-protocol tracking benchmark.

Every adapter yields Seq objects with 0-based frame indices:
  gt   : (N, 7) [t, id, x1, y1, x2, y2, cls]   evaluated classes only
  ign  : (M, 5) [t, x1, y1, x2, y2]           ignore regions
  frames: list of image paths (frame t = frames[t])
"""
import glob
import os
from dataclasses import dataclass, field

import numpy as np

VISDRONE_ROOT = os.environ.get("VISDRONE_ROOT", "/data/datasets/visdrone-vid")
UAVDT_ROOT = os.environ.get("UAVDT_ROOT", "/data/datasets/uavdt_mot")
UAVDT_OFFICIAL = os.environ.get(
    "UAVDT_OFFICIAL", "/data/datasets/uavdt_official/UAV-benchmark-MOTD_v1.0")

VISDRONE_EVAL = (1, 4, 5, 6, 9)        # pedestrian car van truck bus
UAVDT_EVAL = (0,)                      # official MOT GT is class-agnostic
# evaluateTracking.m applies the gt_ignore regions to these sequences only
UAVDT_IGNORE_SEQS = {"M0203", "M0205", "M0208", "M0403", "M0601", "M0602",
                     "M0606", "M0701", "M0802", "M1001", "M1004", "M1007",
                     "M1009", "M1101", "M1301", "M1302", "M1303", "M1401"}


@dataclass
class Seq:
    name: str
    frames: list
    W: int
    H: int
    gt: np.ndarray
    ign: np.ndarray
    classes: tuple
    attrs: dict = field(default_factory=dict)
    ign_rule: str = "mask50"           # see bench_eval.eval_sequence
    agnostic: bool = False             # class-agnostic tracking + eval

    @property
    def T(self):
        return len(self.frames)


def _jpeg_size(path):
    import struct
    with open(path, "rb") as f:
        d = f.read(1 << 20)
    i = 2
    while i < len(d) - 9:
        if d[i] != 0xFF:
            i += 1
            continue
        m = d[i + 1]
        if m in (0xC0, 0xC1, 0xC2):
            h, w = struct.unpack(">HH", d[i + 5:i + 9])
            return w, h
        i += 2 + struct.unpack(">H", d[i + 2:i + 4])[0]
    raise ValueError(f"no SOF marker in {path}")


def visdrone(split):
    """VisDrone2019-MOT (identical videos/annotations to VisDrone2019-VID)."""
    root = (f"{VISDRONE_ROOT}/VisDrone2019-VID-{split}/"
            f"VisDrone2019-VID-{split}")
    out = []
    for name in sorted(os.listdir(f"{root}/sequences")):
        frames = sorted(glob.glob(f"{root}/sequences/{name}/*.jpg"))
        W, H = _jpeg_size(frames[0])
        a = np.loadtxt(f"{root}/annotations/{name}.txt", delimiter=",",
                       ndmin=2)
        a = a[(a[:, 4] > 0) & (a[:, 5] > 0)]
        t = a[:, 0].astype(int) - 1
        box = np.stack([a[:, 2], a[:, 3], a[:, 2] + a[:, 4],
                        a[:, 3] + a[:, 5]], 1)
        cat = a[:, 7].astype(int)
        ev = np.isin(cat, VISDRONE_EVAL)
        ig = np.isin(cat, (0, 11))
        gt = np.concatenate([t[ev, None], a[ev, 1:2], box[ev],
                             cat[ev, None]], 1)
        ign = np.concatenate([t[ig, None], box[ig]], 1)
        out.append(Seq(name, frames, W, H, gt, ign, VISDRONE_EVAL))
    return out


def _uavdt_attrs(name, split):
    p = (f"{os.path.dirname(UAVDT_OFFICIAL)}/M_attr/{split}/"
         f"{name}_attr.txt")
    keys = ("daylight", "night", "fog", "low-alt", "medium-alt", "high-alt",
            "front-view", "side-view", "bird-view", "long-term")
    if not os.path.exists(p):
        return {}
    v = [int(float(x)) for x in open(p).read().replace(",", " ").split()]
    return dict(zip(keys, v))


def uavdt(split):
    """UAVDT-M, official protocol (UAV-benchmark-MOTD evaluateTracking.m):
    GT = *_gt.txt rows with score 1 (class-agnostic: all vehicles);
    results strictly inside a *_gt_ignore.txt box are dropped, for the 18
    test sequences the toolkit lists. Frames come from the converted
    export (DatasetNinja), whose image grid matches the official GT."""
    out = []
    for d in sorted(glob.glob(f"{UAVDT_ROOT}/{split}/M*")):
        name = os.path.basename(d)
        frames = sorted(glob.glob(f"{d}/img1/*.jpg"))
        W, H = _jpeg_size(frames[0])
        # frame,id,x,y,w,h,score,in-view,occlusion
        a = np.loadtxt(f"{UAVDT_OFFICIAL}/GT/{name}_gt.txt", delimiter=",",
                       ndmin=2)
        a = a[(a[:, 6] > 0) & (a[:, 0] >= 1)]
        t = a[:, 0].astype(int) - 1
        gt = np.stack([t, a[:, 1], a[:, 2], a[:, 3], a[:, 2] + a[:, 4],
                       a[:, 3] + a[:, 5], np.zeros(len(a))], 1)
        ign = np.zeros((0, 5))
        ip = f"{UAVDT_OFFICIAL}/GT/{name}_gt_ignore.txt"
        if name in UAVDT_IGNORE_SEQS and os.path.exists(ip) \
                and os.path.getsize(ip) > 0:
            b = np.loadtxt(ip, delimiter=",", ndmin=2)
            ign = np.stack([b[:, 0] - 1, b[:, 2], b[:, 3],
                            b[:, 2] + b[:, 4], b[:, 3] + b[:, 5]], 1)
        s = Seq(name, frames, W, H, gt, ign, UAVDT_EVAL,
                attrs=_uavdt_attrs(name, split), ign_rule="contain",
                agnostic=True)
        out.append(s)
    return out


def subsample(seq, k):
    """Every k-th frame of a sequence (frames 0, k, 2k, ...), with ground
    truth and ignore regions of the kept frames re-indexed to 0, 1, 2, ...
    Identities, classes and evaluation rules are unchanged, so the only
    difference to the full-rate sequence is a k-times larger inter-frame
    motion (the dose intervention of the subsampling study)."""
    import copy
    s = copy.copy(seq)
    s.frames = seq.frames[::k]

    def keep(rows):
        t = rows[:, 0].astype(int)
        r = rows[t % k == 0].copy()
        r[:, 0] = r[:, 0] // k
        return r

    s.gt = keep(seq.gt)
    s.ign = keep(seq.ign) if len(seq.ign) else seq.ign
    return s


def load(dataset, split):
    """split may carry a subsampling suffix: 'test-dev_s2' = every 2nd
    frame of test-dev (see subsample)."""
    import re
    m = re.fullmatch(r"(.+)_s(\d+)", split)
    if m:
        k = int(m.group(2))
        return [subsample(s, k) for s in load(dataset, m.group(1))]
    if dataset == "visdrone":
        return visdrone(split)
    if dataset == "uavdt":
        return uavdt(split)
    raise ValueError(dataset)


if __name__ == "__main__":
    import sys
    ds, sp = sys.argv[1], sys.argv[2]
    seqs = load(ds, sp)
    n_gt = sum(len(s.gt) for s in seqs)
    print(f"{ds}/{sp}: {len(seqs)} sequences, {sum(s.T for s in seqs)} "
          f"frames, {n_gt} GT boxes, "
          f"{sum(len(s.ign) for s in seqs)} ignore boxes")
    for s in seqs[:3]:
        u, c = np.unique(s.gt[:, 6], return_counts=True)
        print(" ", s.name, s.T, f"{s.W}x{s.H}", dict(zip(u.astype(int), c)),
              s.attrs)
