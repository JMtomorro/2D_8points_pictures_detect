#!/usr/bin/env bash
# B8.9: attack hard_holdout identity, starting from B8.8b (first hard nonid 50%)
set -euo pipefail
cd /home/shennanfeng/Desktop/3D-vision_project
source scripts/activate_hccepose.sh
MANIFEST=data/03_network/bb8_v3_b8_spaced_mix_pad120/manifest.jsonl
INIT8B=data/04_train/corner_heatmap_v3_b8_8b_vis_strong/best.pt
INIT=data/04_train/corner_heatmap_v3_b8_spaced_ft/best.pt
REAL=data/03_network/bb8_v3_b8_spaced_mix_pad120/real_only_manifest.jsonl
LOG=data/05_test/_runtime/B8.9_runner.log
mkdir -p data/05_test/_runtime
exec 9>"data/05_test/_runtime/B8.9.lock"
flock -n 9 || { echo "another B8.9 runner holds the lock"; exit 1; }

run_one () {
  local name="$1"; shift
  local out="data/04_train/corner_heatmap_v3_${name}"
  if [[ -f "$out/summary.json" && "${FORCE:-0}" != "1" ]]; then
    echo "SKIP $name (summary exists)" | tee -a "$LOG"
    return 0
  fi
  echo "===== START $name $(date -Iseconds) =====" | tee -a "$LOG"
  python scripts/03_network/train_corner_vis_v1.py \
    --manifest "$MANIFEST" --output "$out" --force "$@" \
    2>&1 | tee "data/05_test/_runtime/train_${name}.log" | tee -a "$LOG"
  echo "===== END $name $(date -Iseconds) =====" | tee -a "$LOG"
}

# Render 8b video while training starts (background)
python scripts/05_test/run_video_cube_overlay.py \
  --video data/00_raw/test_video/head_left_rgb_raw.mp4 \
  --detector data/04_train/yolo_action4_b1c_mix/weights/best.pt \
  --corner-ckpt "$INIT8B" \
  --corner-decoder local_softargmax --crop-padding 1.20 \
  --draw-mode corners --ema 0 --vis-thresh 0.5 \
  --output data/05_test/VIEW_B8_B8.8b_ema0_full.mp4 \
  --stride 2 --max-frames 2000 --start-frame 0 \
  > data/05_test/_runtime/video_b88b.log 2>&1 &
VIDPID=$!

COMMON=(
  --epochs 35 --batch-size 8 --learning-rate 2e-4 --backbone-lr 2e-5
  --heatmap-size 64 --sigma 2.4 --real-sample-weight 16
  --coord-weight 5 --topo-weight 0.75
  --synth-vis-weight 0 --freeze-backbone --strong-aug --seed 20260731
)

# 9a: from 8b, heavier hard oversample, hard_focus select
run_one b8_9a_hard_focus \
  --init-ckpt "$INIT8B" --exp-name B8.9a \
  --hypothesis "from8b; hard_w=5; hard_focus select; vis_w=2" \
  "${COMMON[@]}" --hard-sample-weight 5.0 --vis-weight 2.0 --invis-hm-weight 0.35 \
  --select-mode hard_focus --drop-vis-p 0.0

# 9b: corner-drop aug to create more invisibles
run_one b8_9b_drop_vis \
  --init-ckpt "$INIT8B" --exp-name B8.9b \
  --hypothesis "from8b; drop_vis_p=0.35; holdout_mix" \
  "${COMMON[@]}" --hard-sample-weight 3.5 --vis-weight 1.5 --invis-hm-weight 0.5 \
  --select-mode holdout_mix --drop-vis-p 0.35

# 9c: from spaced_ft fresh with hard_focus + drop + heavy hard
run_one b8_9c_fresh_hard \
  --init-ckpt "$INIT" --exp-name B8.9c \
  --hypothesis "from spaced_ft; hard_focus+drop_vis; hard_w=5" \
  "${COMMON[@]}" --hard-sample-weight 5.0 --vis-weight 2.0 --invis-hm-weight 0.5 \
  --select-mode hard_focus --drop-vis-p 0.40

# 9d: continue 8b longer with mild lr, holdout_mix
run_one b8_9d_continue8b \
  --init-ckpt "$INIT8B" --exp-name B8.9d \
  --hypothesis "continue 8b mild; holdout_mix; hard_w=4" \
  --epochs 40 --batch-size 8 --learning-rate 1e-4 --backbone-lr 1e-5 \
  --heatmap-size 64 --sigma 2.4 --real-sample-weight 16 --hard-sample-weight 4.0 \
  --coord-weight 5 --topo-weight 0.75 --vis-weight 2.0 --invis-hm-weight 0.4 \
  --synth-vis-weight 0 --select-mode holdout_mix --drop-vis-p 0.2 \
  --freeze-backbone --strong-aug --seed 20260731

wait "$VIDPID" || true

python scripts/05_test/eval_corner_vis_compare.py \
  --manifest "$REAL" \
  --output data/05_test/COMPARE_B8.9_hard_focus.json \
  --ckpts \
    spaced_ft="$INIT" \
    B8.8b="$INIT8B" \
    B8.9a=data/04_train/corner_heatmap_v3_b8_9a_hard_focus/best.pt \
    B8.9b=data/04_train/corner_heatmap_v3_b8_9b_drop_vis/best.pt \
    B8.9c=data/04_train/corner_heatmap_v3_b8_9c_fresh_hard/best.pt \
    B8.9d=data/04_train/corner_heatmap_v3_b8_9d_continue8b/best.pt \
  2>&1 | tee -a "$LOG"

python3 - <<'PY' 2>&1 | tee -a "$LOG"
import json
from pathlib import Path
c=json.loads(Path('data/05_test/COMPARE_B8.9_hard_focus.json').read_text())
print('name | hard_mean/non | spaced_mean/non | real_val mean/non | tn')
best=None; best_key=None
for k,v in c.items():
    hh=v.get('real_hard_holdout',{}); sh=v.get('real_spaced_holdout',{}); rv=v.get('real_val',{})
    vis=v.get('_visibility') or {}
    print(f"{k:10} | {hh.get('mean'):.1f}/{hh.get('non'):.0%} | {sh.get('mean'):.1f}/{sh.get('non'):.0%} | {rv.get('mean'):.1f}/{rv.get('non'):.0%} | {vis.get('tn')}")
    if str(k).startswith('B8.9') and hh.get('non') is not None:
        key=(hh['non'], hh['mean'])
        if best_key is None or key < best_key:
            best_key=key; best=k
Path('data/05_test/_runtime/B8.9_best_name.txt').write_text((best or 'B8.9a')+'\n')
print('BEST_HARD', best)
PY

BEST=$(cat data/05_test/_runtime/B8.9_best_name.txt)
case "$BEST" in
  B8.9a) CKPT=data/04_train/corner_heatmap_v3_b8_9a_hard_focus/best.pt ;;
  B8.9b) CKPT=data/04_train/corner_heatmap_v3_b8_9b_drop_vis/best.pt ;;
  B8.9c) CKPT=data/04_train/corner_heatmap_v3_b8_9c_fresh_hard/best.pt ;;
  B8.9d) CKPT=data/04_train/corner_heatmap_v3_b8_9d_continue8b/best.pt ;;
  *) CKPT=data/04_train/corner_heatmap_v3_b8_9a_hard_focus/best.pt ;;
esac

python scripts/05_test/run_video_cube_overlay.py \
  --video data/00_raw/test_video/head_left_rgb_raw.mp4 \
  --detector data/04_train/yolo_action4_b1c_mix/weights/best.pt \
  --corner-ckpt "$CKPT" \
  --corner-decoder local_softargmax --crop-padding 1.20 \
  --draw-mode corners --ema 0 --vis-thresh 0.5 \
  --output "data/05_test/VIEW_B8_${BEST}_ema0_full.mp4" \
  --stride 2 --max-frames 2000 --start-frame 0 2>&1 | tee -a "$LOG"

echo "ALL B8.9 DONE $(date -Iseconds) best=$BEST" | tee -a "$LOG"
