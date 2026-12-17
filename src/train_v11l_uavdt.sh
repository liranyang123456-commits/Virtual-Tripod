#!/usr/bin/env bash
# YOLO11l on UAVDT-M train (26 seqs, every 2nd frame), val = 4 held-out
# train seqs; the 20 test sequences are never used for training/selection.
set -u
cd /data/ego_uav
mkdir -p runs && cp -f /data/ego_uav/yolo11l.pt runs/yolo11n.pt   # offline AMP check
cd runs
nohup /data/ego_uav/venv_yolo/bin/yolo detect train model=/data/ego_uav/yolo11l.pt \
  data=/data/ego_uav/uavdt_yolo/uavdt.yaml imgsz=1024 epochs=25 batch=16 \
  workers=12 cache=False close_mosaic=5 patience=0 device=0 \
  project=/data/ego_uav/runs name=uavdt_v11l_1024_v2 exist_ok=True \
  > /data/ego_uav/runs/uavdt_v11l_1024_v2.log 2>&1 < /dev/null &
echo "pid $!"
