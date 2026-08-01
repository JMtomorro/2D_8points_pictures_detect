#!/usr/bin/env bash
# Single-flight B8.7 runner (skip finished outputs unless FORCE=1)
set -euo pipefail
cd /home/shennanfeng/Desktop/3D-vision_project
source scripts/activate_hccepose.sh
MANIFEST=data/03_network/bb8_v3_b8_spaced_mix_pad120/manifest.jsonl
INIT=data/04_train/corner_heatmap_v3_b8_spaced_ft/best.pt
REAL=data/03_network/bb8_v3_b8_spaced_mix_pad120/real_only_manifest.jsonl
LOG=data/05_test/_runtime/B8.7_runner_clean.log
mkdir -p data/05_test/_runtime
exec 9>"data/05_test/_runtime/B8.7.lock"
flock -n 9 || { echo "another B8.7 runner holds the lock"; exit 1; }

run_one () {
  local name="$1"; shift
  local out="data/04_train/corner_heatmap_v3_${name}"
  if [[ -f "$out/summary.json" && "${FORCE:-0}" != "1" ]]; then
    echo "SKIP $name (summary exists)" | tee -a "$LOG"
    return 0
  fi
  echo "===== START $name $(date -Iseconds) =====" | tee -a "$LOG"
  python scripts/03_network/train_corner_vis_v1.py \
    --manifest "$MANIFEST" --init-ckpt "$INIT" --output "$out" --force "$@" \
    2>&1 | tee "data/05_test/_runtime/train_${name}.log" | tee -a "$LOG"
  echo "===== END $name $(date -Iseconds) =====" | tee -a "$LOG"
}

# 7a already finished once — keep unless FORCE=1
run_one b8_7a_vis \
  --exp-name B8.7a --hypothesis "vis_head + visible-only coord; vis_w=1 invis_hm=0.25 freeze" \
  --epochs 30 --batch-size 8 --learning-rate 3e-4 --backbone-lr 3e-5 \
  --heatmap-size 64 --sigma 2.4 --real-sample-weight 16 --hard-sample-weight 2.5 \
  --coord-weight 5 --topo-weight 0.75 --vis-weight 1.0 --invis-hm-weight 0.25 \
  --freeze-backbone --strong-aug --seed 20260731

run_one b8_7b_vis_strong \
  --exp-name B8.7b --hypothesis "heavier vis BCE vis_w=2.5" \
  --epochs 30 --batch-size 8 --learning-rate 3e-4 --backbone-lr 3e-5 \
  --heatmap-size 64 --sigma 2.4 --real-sample-weight 16 --hard-sample-weight 2.5 \
  --coord-weight 5 --topo-weight 0.75 --vis-weight 2.5 --invis-hm-weight 0.25 \
  --freeze-backbone --strong-aug --seed 20260731

run_one b8_7c_invis_hm \
  --exp-name B8.7c --hypothesis "strong invisible heatmap suppression invis_hm=1.0" \
  --epochs 30 --batch-size 8 --learning-rate 3e-4 --backbone-lr 3e-5 \
  --heatmap-size 64 --sigma 2.4 --real-sample-weight 16 --hard-sample-weight 2.5 \
  --coord-weight 5 --topo-weight 0.75 --vis-weight 1.0 --invis-hm-weight 1.0 \
  --freeze-backbone --strong-aug --seed 20260731

run_one b8_7d_unfreeze \
  --exp-name B8.7d --hypothesis "unfreeze backbone small lr; vis_w=1.5" \
  --epochs 25 --batch-size 8 --learning-rate 2e-4 --backbone-lr 2e-5 \
  --heatmap-size 64 --sigma 2.4 --real-sample-weight 16 --hard-sample-weight 2.5 \
  --coord-weight 5 --topo-weight 0.75 --vis-weight 1.5 --invis-hm-weight 0.35 \
  --strong-aug --seed 20260731

python scripts/05_test/eval_corner_vis_compare.py \
  --manifest "$REAL" \
  --output data/05_test/COMPARE_B8.7_visibility_suite.json \
  --ckpts \
    spaced_ft="$INIT" \
    B8.7a=data/04_train/corner_heatmap_v3_b8_7a_vis/best.pt \
    B8.7b=data/04_train/corner_heatmap_v3_b8_7b_vis_strong/best.pt \
    B8.7c=data/04_train/corner_heatmap_v3_b8_7c_invis_hm/best.pt \
    B8.7d=data/04_train/corner_heatmap_v3_b8_7d_unfreeze/best.pt \
  2>&1 | tee -a "$LOG"

# Render videos for spaced_ft baseline style + best vis later; always render 7a gated
python scripts/05_test/run_video_cube_overlay.py \
  --video data/00_raw/test_video/head_left_rgb_raw.mp4 \
  --detector data/04_train/yolo_action4_b1c_mix/weights/best.pt \
  --corner-ckpt data/04_train/corner_heatmap_v3_b8_7a_vis/best.pt \
  --corner-decoder local_softargmax --crop-padding 1.20 \
  --draw-mode corners --ema 0 --vis-thresh 0.5 \
  --output data/05_test/VIEW_B8_vis7a_ema0_full.mp4 \
  --stride 2 --max-frames 2000 --start-frame 0 2>&1 | tee -a "$LOG"

echo "ALL B8.7 CLEAN RUNS DONE $(date -Iseconds)" | tee -a "$LOG"
