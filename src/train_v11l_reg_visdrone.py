#!/usr/bin/env python3
"""Zero-leakage backbone-frozen + clean-frame fine-tuning of YOLO11l on VisDrone2019-MOT.

Training uses VisDrone2019-MOT train frames (stride-5, 4,868 frames, 10 classes)
with strict checkpoint selection on VisDrone2019-MOT val (5 evaluated MOT classes).
test-dev is never accessed during training or checkpoint selection.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="yolo11l.pt")
    ap.add_argument("--train-yaml", required=True, help="Stride-5 VisDrone train/val YAML")
    ap.add_argument("--val-yaml", required=True, help="Full VisDrone val YAML")
    ap.add_argument("--project", default="runs")
    ap.add_argument("--device", default="0")
    a = ap.parse_args()

    # Stage 1: Freeze first 10 backbone layers to prevent 56-sequence background overfitting
    m1 = YOLO(a.weights)
    m1.train(
        data=a.train_yaml,
        imgsz=1280,
        epochs=12,
        batch=16,
        nbs=64,
        workers=8,
        device=a.device,
        freeze=10,
        optimizer="AdamW",
        lr0=3.5e-4,
        lrf=0.05,
        cos_lr=True,
        warmup_epochs=1.0,
        weight_decay=0.01,
        mosaic=1.0,
        mixup=0.1,
        scale=0.5,
        close_mosaic=3,
        patience=6,
        cache=False,
        plots=False,
        seed=0,
        deterministic=True,
        project=a.project,
        name="v11l_reg1280",
        exist_ok=True,
    )
    stage1_best = Path(a.project) / "v11l_reg1280" / "weights" / "best.pt"

    # Stage 2: Clean-frame (mosaic=0) low-LR refinement for 3 epochs (freeze=12)
    m2 = YOLO(str(stage1_best))
    m2.train(
        data=a.train_yaml,
        imgsz=1280,
        epochs=3,
        batch=16,
        nbs=64,
        workers=4,
        device=a.device,
        freeze=12,
        optimizer="AdamW",
        lr0=4.5e-5,
        lrf=0.05,
        cos_lr=True,
        warmup_epochs=0.2,
        weight_decay=0.01,
        mosaic=0.0,
        mixup=0.0,
        erasing=0.0,
        auto_augment=None,
        scale=0.25,
        translate=0.05,
        fliplr=0.5,
        cache=False,
        plots=False,
        seed=0,
        deterministic=True,
        project=a.project,
        name="v11l_clean1280",
        exist_ok=True,
    )
    stage2_best = Path(a.project) / "v11l_clean1280" / "weights" / "best.pt"

    # Verify 5 evaluated VisDrone MOT classes on val
    for tag, ckpt in (("v11l_reg1280", stage1_best), ("v11l_clean1280", stage2_best)):
        r = YOLO(str(ckpt)).val(
            data=a.val_yaml,
            imgsz=1280,
            batch=16,
            device=a.device,
            plots=False,
            verbose=False,
            classes=[0, 3, 4, 5, 8],
        )
        print(f"[{tag}] VisDrone val 5-cls mAP50={r.box.map50:.4f}, mAP50-95={r.box.map:.4f}")


if __name__ == "__main__":
    main()
