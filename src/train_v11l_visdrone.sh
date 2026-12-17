#!/usr/bin/env bash
# Strong detector for the standard-protocol tracking study (2026-12-15).
# YOLO11l @1280 on VisDrone2019-MOT train (every 2nd frame, 10 classes),
# model selection on val; test-dev is never touched during training.
set -euo pipefail
W=/data/work
D=/data/datasets/visdrone_yolo
mkdir -p $W/models $W/runs
if [ ! -s $W/models/yolo11l.pt ]; then
  curl -sSL -o $W/models/yolo11l.pt \
    https://hf-mirror.com/Ultralytics/YOLO11/resolve/main/yolo11l.pt
fi
python3 - << 'PY'
import glob
fs = sorted(glob.glob("/data/datasets/visdrone_yolo/images/train/*/*.jpg"))
keep = [f for f in fs if int(f[-11:-4]) % 2 == 1]
open("/data/datasets/visdrone_yolo/train_half.txt", "w").write("\n".join(keep) + "\n")
print("train frames", len(fs), "kept", len(keep))
PY
cat > $D/visdrone_mot_half.yaml << 'YML'
path: /data/datasets/visdrone_yolo
train: train_half.txt
val: images/val
names:
  0: pedestrian
  1: people
  2: bicycle
  3: car
  4: van
  5: truck
  6: tricycle
  7: awning-tricycle
  8: bus
  9: motor
YML
cd $W/runs
nohup yolo detect train model=$W/models/yolo11l.pt data=$D/visdrone_mot_half.yaml \
  imgsz=1280 epochs=30 batch=8 nbs=64 workers=16 cache=ram close_mosaic=5 \
  patience=10 device=0 project=$W/runs name=v11l_1280 exist_ok=True \
  > $W/runs/v11l_1280.log 2>&1 < /dev/null &
echo "started pid $!"
