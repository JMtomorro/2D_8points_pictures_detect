#!/usr/bin/env bash
# B8.8: fix vis supervision (no synth vis) + holdout_mix selection
set -euo pipefail
cd /home/shennanfeng/Desktop/3D-vision_project
source scripts/activate_hccepose.sh
MANIFEST=data/03_network/bb8_v3_b8_spaced_mix_pad120/manifest.jsonl
INIT=data/04_train/corner_heatmap_v3_b8_spaced_ft/best.pt
INIT7B=data/04_train/corner_heatmap_v3_b8_7b_vis_strong/best.pt
REAL=data/03_network/bb8_v3_b8_spaced_mix_pad120/real_only_manifest.jsonl
LOG=data/05_test/_runtime/B8.8_runner.log
mkdir -p data/05_test/_runtime
exec 9>"data/05_test/_runtime/B8.8.lock"
flock -n 9 || { echo "another B8.8 runner holds the lock"; exit 1; }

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

COMMON=(
  --epochs 30 --batch-size 8 --learning-rate 3e-4 --backbone-lr 3e-5
  --heatmap-size 64 --sigma 2.4 --real-sample-weight 16 --hard-sample-weight 2.5
  --coord-weight 5 --topo-weight 0.75
  --synth-vis-weight 0 --select-mode holdout_mix
  --freeze-backbone --strong-aug --seed 20260731
)

run_one b8_8a_nosynth_vis \
  --init-ckpt "$INIT" --exp-name B8.8a \
  --hypothesis "synth_vis=0 + holdout_mix select; vis_w=1" \
  "${COMMON[@]}" --vis-weight 1.0 --invis-hm-weight 0.25

run_one b8_8b_vis_strong \
  --init-ckpt "$INIT" --exp-name B8.8b \
  --hypothesis "synth_vis=0 + holdout_mix; vis_w=2.0" \
  "${COMMON[@]}" --vis-weight 2.0 --invis-hm-weight 0.25

run_one b8_8c_invis_hm \
  --init-ckpt "$INIT" --exp-name B8.8c \
  --hypothesis "synth_vis=0 + holdout_mix; invis_hm=1.0" \
  "${COMMON[@]}" --vis-weight 1.0 --invis-hm-weight 1.0

run_one b8_8d_from7b \
  --init-ckpt "$INIT7B" --exp-name B8.8d \
  --hypothesis "init=7b + synth_vis=0 + holdout_mix" \
  "${COMMON[@]}" --vis-weight 1.5 --invis-hm-weight 0.35

python scripts/05_test/eval_corner_vis_compare.py \
  --manifest "$REAL" \
  --output data/05_test/COMPARE_B8.8_visibility_fix.json \
  --ckpts \
    spaced_ft="$INIT" \
    B8.7b="$INIT7B" \
    B8.8a=data/04_train/corner_heatmap_v3_b8_8a_nosynth_vis/best.pt \
    B8.8b=data/04_train/corner_heatmap_v3_b8_8b_vis_strong/best.pt \
    B8.8c=data/04_train/corner_heatmap_v3_b8_8c_invis_hm/best.pt \
    B8.8d=data/04_train/corner_heatmap_v3_b8_8d_from7b/best.pt \
  2>&1 | tee -a "$LOG"

# pick best by spaced_holdout mean from compare via python, render that + 8a
python3 - <<'PY' 2>&1 | tee -a "$LOG"
import json
from pathlib import Path
c=json.loads(Path('data/05_test/COMPARE_B8.8_visibility_fix.json').read_text())
rows=[]
for k,v in c.items():
    sh=v.get('real_spaced_holdout',{})
    hh=v.get('real_hard_holdout',{})
    rows.append((k, sh.get('mean'), sh.get('non'), hh.get('mean'), hh.get('non'), (v.get('_visibility') or {}).get('tn')))
print('name | spaced_mean | spaced_non | hard_mean | hard_non | tn')
for r in rows:
    print(r)
# best = lowest spaced mean among B8.8*
cands=[r for r in rows if str(r[0]).startswith('B8.8') and r[1] is not None]
best=min(cands, key=lambda x: x[1])[0] if cands else 'B8.8a'
Path('data/05_test/_runtime/B8.8_best_name.txt').write_text(best+'\n')
print('BEST_FOR_VIDEO', best)
PY

BEST=$(cat data/05_test/_runtime/B8.8_best_name.txt)
case "$BEST" in
  B8.8a) CKPT=data/04_train/corner_heatmap_v3_b8_8a_nosynth_vis/best.pt ;;
  B8.8b) CKPT=data/04_train/corner_heatmap_v3_b8_8b_vis_strong/best.pt ;;
  B8.8c) CKPT=data/04_train/corner_heatmap_v3_b8_8c_invis_hm/best.pt ;;
  B8.8d) CKPT=data/04_train/corner_heatmap_v3_b8_8d_from7b/best.pt ;;
  *) CKPT=data/04_train/corner_heatmap_v3_b8_8a_nosynth_vis/best.pt ;;
esac

python scripts/05_test/run_video_cube_overlay.py \
  --video data/00_raw/test_video/head_left_rgb_raw.mp4 \
  --detector data/04_train/yolo_action4_b1c_mix/weights/best.pt \
  --corner-ckpt "$CKPT" \
  --corner-decoder local_softargmax --crop-padding 1.20 \
  --draw-mode corners --ema 0 --vis-thresh 0.5 \
  --output "data/05_test/VIEW_B8_${BEST}_ema0_full.mp4" \
  --stride 2 --max-frames 2000 --start-frame 0 2>&1 | tee -a "$LOG"

echo "ALL B8.8 DONE $(date -Iseconds) best=$BEST" | tee -a "$LOG"
