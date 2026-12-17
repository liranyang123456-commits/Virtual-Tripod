"""Overlay suspicious small seg classes on RGB to visually identify vehicles."""
import glob

import cv2
import numpy as np

CASES = [
    ("/data/datasets/midair/PLE_training/spring", 5),
    ("/data/datasets/midair/PLE_training/spring", 13),
    ("/data/datasets/midair/Kite_training/cloudy", 1),
    ("/data/datasets/midair/Kite_training/cloudy", 6),
]
for root, cls in CASES:
    segs = sorted(glob.glob(f"{root}/segmentation/*/*.PNG"))
    cols = sorted(glob.glob(f"{root}/color_left/*/*.JPEG"))
    scene = root.split("/")[-2] + "-" + root.split("/")[-1]
    found = 0
    canvas_rows = []
    for s, c in zip(segs, cols):
        seg = cv2.imread(s, cv2.IMREAD_UNCHANGED)
        rgb = cv2.imread(c)
        if seg is None or rgb is None or seg.shape[:2] != rgb.shape[:2]:
            continue
        m = (seg == cls).astype(np.uint8)
        if m.sum() < 300:  # need some presence
            continue
        ys, xs = np.where(m)
        y0, y1 = max(0, ys.mean()-96), min(seg.shape[0], ys.mean()+96)
        x0, x1 = max(0, xs.mean()-96), min(seg.shape[1], xs.mean()+96)
        crop = rgb[int(y0):int(y1), int(x0):int(x1)].copy()
        segc = m[int(y0):int(y1), int(x0):int(x1)]
        crop[segc > 0] = (0, 0, 255)  # highlight class in red
        canvas_rows.append(crop)
        found += 1
        if found >= 3:
            break
    if canvas_rows:
        h = max(r.shape[0] for r in canvas_rows)
        canvas = np.concatenate([cv2.copyMakeBorder(r, 0, h-r.shape[0], 0, 0,
                                cv2.BORDER_CONSTANT, value=(0,0,0)) for r in canvas_rows], axis=1)
        out = f"/tmp/classprobe_{scene}_c{cls}.jpg"
        cv2.imwrite(out, cv2.resize(canvas, (canvas.shape[1]//2*2, canvas.shape[0]//2*2)),
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(out, "n_crops:", found)
    else:
        print(f"{scene} class {cls}: no dense presence found")
