#!/usr/bin/env bash
# YOLO finetune on cleaned b1c labels (called by launch_*.sh).
# Lower RAM pressure for machines with no swap; save every epoch.
set -euo pipefail

ROOT=/home/shennanfeng/Desktop/3D-vision_project
cd "$ROOT"
# shellcheck disable=SC1091
source scripts/activate_hccepose.sh

if ! nvidia-smi &>/dev/null; then
  echo "ERROR: NVIDIA driver not usable (nvidia-smi failed)." >&2
  echo "Try: reboot, or recreate /dev/nvidia* then re-run." >&2
  exit 1
fi

rm -f data/03_network/yolo_action4_b1c_mix/labels/train.cache \
      data/03_network/yolo_action4_b1c_mix/labels/val.cache
mkdir -p data/04_train/yolo_action4_b1c_mix_clean/weights

# batch=8 workers=2: avoid system-RAM OOM (this laptop has 0 swap).
# save_period=1: keep epoch checkpoints if process dies later.
exec yolo detect train \
  model=data/04_train/yolo_action4_b1c_mix/weights/best.pt \
  data=data/03_network/yolo_action4_b1c_mix/data.yaml \
  epochs=30 \
  batch=8 \
  workers=2 \
  imgsz=640 \
  patience=12 \
  save_period=1 \
  cache=False \
  project=data/04_train \
  name=yolo_action4_b1c_mix_clean \
  exist_ok=true \
  pretrained=true \
  device=0
