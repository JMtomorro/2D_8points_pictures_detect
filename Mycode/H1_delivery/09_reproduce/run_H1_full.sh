#!/usr/bin/env bash
# Reproduce delivery H1 full video from this package (paths relative to project root).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
source scripts/activate_hccepose.sh

PKG=Mycode/H1_delivery
OUT=${1:-"$PKG/07_results/full/REPRO_H1_full.mp4"}
mkdir -p "$(dirname "$OUT")"

python scripts/05_test/run_video_cube_overlay.py \
  --video data/00_raw/test_video/head_left_rgb_raw.mp4 \
  --detector "$PKG/04_weights/detector/best.pt" \
  --corner-ckpt "$PKG/04_weights/corner_b812a/best.pt" \
  --corner-decoder local_softargmax \
  --crop-padding 1.20 \
  --draw-mode corners \
  --vis-draw-mode all \
  --ema 0 \
  --stride 2 \
  --temporal-structure t3.4 \
  --ref-bank "$PKG/03_configs/ref_bank_v1.json" \
  --reliability-calib "$PKG/03_configs/reliability_calibration.json" \
  --det-evidence-gate \
  --det-evidence-topk 5 \
  --det-evidence-min-peak 0.40 \
  --det-evidence-min-score 0.18 \
  --family-hysteresis h1 \
  --start-frame 0 --max-frames 1425 \
  --output "$OUT" \
  --telemetry-jsonl "${OUT%.mp4}.jsonl"

echo "wrote $OUT"
