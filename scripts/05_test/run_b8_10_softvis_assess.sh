#!/usr/bin/env bash
# B8.10: assessment-friendly all-8 + push hard identity from B8.8b
set -euo pipefail
cd /home/shennanfeng/Desktop/3D-vision_project
source scripts/activate_hccepose.sh
MANIFEST=data/03_network/bb8_v3_b8_spaced_mix_pad120/manifest.jsonl
INIT8B=data/04_train/corner_heatmap_v3_b8_8b_vis_strong/best.pt
INIT=data/04_train/corner_heatmap_v3_b8_spaced_ft/best.pt
REAL=data/03_network/bb8_v3_b8_spaced_mix_pad120/real_only_manifest.jsonl
DET=data/04_train/yolo_action4_b1c_mix/weights/best.pt
VID=data/00_raw/test_video/head_left_rgb_raw.mp4
LOG=data/05_test/_runtime/B8.10_runner.log
mkdir -p data/05_test/_runtime
exec 9>"data/05_test/_runtime/B8.10.lock"
flock -n 9 || { echo "another B8.10 runner holds the lock"; exit 1; }

# --- Assessment videos: always draw 8 corners (teacher path) ---
echo "===== ASSESS VIDEOS $(date -Iseconds) =====" | tee -a "$LOG"
python scripts/05_test/run_video_cube_overlay.py \
  --video "$VID" --detector "$DET" --corner-ckpt "$INIT8B" \
  --corner-decoder local_softargmax --crop-padding 1.20 \
  --draw-mode corners --ema 0 --vis-draw-mode all \
  --output data/05_test/VIEW_B8_B8.8b_all8_ema0_full.mp4 \
  --stride 2 --max-frames 2000 --start-frame 0 2>&1 | tee -a "$LOG"

python scripts/05_test/run_video_cube_overlay.py \
  --video "$VID" --detector "$DET" --corner-ckpt "$INIT8B" \
  --corner-decoder local_softargmax --crop-padding 1.20 \
  --draw-mode corners --ema 0 --vis-draw-mode soft --vis-thresh 0.5 \
  --output data/05_test/VIEW_B8_B8.8b_soft8_ema0_full.mp4 \
  --stride 2 --max-frames 2000 --start-frame 0 2>&1 | tee -a "$LOG"

python scripts/05_test/run_video_cube_overlay.py \
  --video "$VID" --detector "$DET" --corner-ckpt "$INIT" \
  --corner-decoder local_softargmax --crop-padding 1.20 \
  --draw-mode corners --ema 0 --vis-draw-mode all \
  --output data/05_test/VIEW_B8_spaced_ft_all8_ema0_full.mp4 \
  --stride 2 --max-frames 2000 --start-frame 0 2>&1 | tee -a "$LOG"

run_one () {
  local name="$1"; shift
  local out="data/04_train/corner_heatmap_v3_${name}"
  if [[ -f "$out/summary.json" && "${FORCE:-0}" != "1" ]]; then
    echo "SKIP $name" | tee -a "$LOG"; return 0
  fi
  echo "===== START $name $(date -Iseconds) =====" | tee -a "$LOG"
  python scripts/03_network/train_corner_vis_v1.py \
    --manifest "$MANIFEST" --output "$out" --force "$@" \
    2>&1 | tee "data/05_test/_runtime/train_${name}.log" | tee -a "$LOG"
  echo "===== END $name $(date -Iseconds) =====" | tee -a "$LOG"
}

# Milder vis so model keeps all-8 peaks usable for assessment
COMMON=(
  --epochs 35 --batch-size 8 --heatmap-size 64 --sigma 2.4
  --real-sample-weight 16 --coord-weight 5 --topo-weight 1.0
  --synth-vis-weight 0 --strong-aug --seed 20260731
)

# 10a: from 8b, soft vis, hard_focus, freeze
run_one b8_10a_softvis_hard \
  --init-ckpt "$INIT8B" --exp-name B8.10a \
  --hypothesis "from8b; soft vis_w=0.5; hard_focus; topo=1" \
  "${COMMON[@]}" --learning-rate 2e-4 --backbone-lr 2e-5 \
  --hard-sample-weight 5.0 --vis-weight 0.5 --invis-hm-weight 0.15 \
  --select-mode hard_focus --drop-vis-p 0.15 --freeze-backbone

# 10b: from 8b, unfreeze tiny lr
run_one b8_10b_unfreeze \
  --init-ckpt "$INIT8B" --exp-name B8.10b \
  --hypothesis "from8b; unfreeze tiny; soft vis; hard_focus" \
  "${COMMON[@]}" --learning-rate 1e-4 --backbone-lr 1e-5 \
  --hard-sample-weight 4.0 --vis-weight 0.75 --invis-hm-weight 0.2 \
  --select-mode hard_focus --drop-vis-p 0.2

# 10c: from spaced_ft + soft vis + hard_focus (no aggressive gate training)
run_one b8_10c_spaced_softvis \
  --init-ckpt "$INIT" --exp-name B8.10c \
  --hypothesis "from spaced_ft; softvis; hard_focus; hard_w=5" \
  "${COMMON[@]}" --learning-rate 2e-4 --backbone-lr 2e-5 \
  --hard-sample-weight 5.0 --vis-weight 0.5 --invis-hm-weight 0.15 \
  --select-mode hard_focus --drop-vis-p 0.25 --freeze-backbone

# 10d: from 8b, holdout_mix, higher topo for structure/ID
run_one b8_10d_topo \
  --init-ckpt "$INIT8B" --exp-name B8.10d \
  --hypothesis "from8b; topo=1.5; holdout_mix; soft vis" \
  "${COMMON[@]}" --learning-rate 1.5e-4 --backbone-lr 1.5e-5 \
  --hard-sample-weight 4.0 --vis-weight 0.5 --invis-hm-weight 0.2 \
  --topo-weight 1.5 --select-mode holdout_mix --drop-vis-p 0.2 --freeze-backbone

python scripts/05_test/eval_corner_vis_compare.py \
  --manifest "$REAL" \
  --output data/05_test/COMPARE_B8.10_softvis_hard.json \
  --ckpts \
    spaced_ft="$INIT" \
    B8.8b="$INIT8B" \
    B8.10a=data/04_train/corner_heatmap_v3_b8_10a_softvis_hard/best.pt \
    B8.10b=data/04_train/corner_heatmap_v3_b8_10b_unfreeze/best.pt \
    B8.10c=data/04_train/corner_heatmap_v3_b8_10c_spaced_softvis/best.pt \
    B8.10d=data/04_train/corner_heatmap_v3_b8_10d_topo/best.pt \
  2>&1 | tee -a "$LOG"

python3 - <<'PY' 2>&1 | tee -a "$LOG"
import json
from pathlib import Path
c=json.loads(Path('data/05_test/COMPARE_B8.10_softvis_hard.json').read_text())
print('name | hard_m/non | spaced_m/non | real_val m/non')
best=None; key=None
for k,v in c.items():
    hh=v.get('real_hard_holdout',{}); sh=v.get('real_spaced_holdout',{}); rv=v.get('real_val',{})
    print(f"{k:10} | {hh.get('mean'):.1f}/{hh.get('non'):.0%} | {sh.get('mean'):.1f}/{sh.get('non'):.0%} | {rv.get('mean'):.1f}/{rv.get('non'):.0%}")
    if str(k).startswith('B8.10'):
        kk=(hh.get('non',1), hh.get('mean',999), rv.get('mean',999))
        if key is None or kk<key: key=kk; best=k
Path('data/05_test/_runtime/B8.10_best_name.txt').write_text((best or 'B8.10a')+'\n')
print('BEST', best)
PY

BEST=$(cat data/05_test/_runtime/B8.10_best_name.txt)
case "$BEST" in
  B8.10a) CKPT=data/04_train/corner_heatmap_v3_b8_10a_softvis_hard/best.pt ;;
  B8.10b) CKPT=data/04_train/corner_heatmap_v3_b8_10b_unfreeze/best.pt ;;
  B8.10c) CKPT=data/04_train/corner_heatmap_v3_b8_10c_spaced_softvis/best.pt ;;
  B8.10d) CKPT=data/04_train/corner_heatmap_v3_b8_10d_topo/best.pt ;;
  *) CKPT=data/04_train/corner_heatmap_v3_b8_10a_softvis_hard/best.pt ;;
esac

python scripts/05_test/run_video_cube_overlay.py \
  --video "$VID" --detector "$DET" --corner-ckpt "$CKPT" \
  --corner-decoder local_softargmax --crop-padding 1.20 \
  --draw-mode corners --ema 0 --vis-draw-mode all \
  --output "data/05_test/VIEW_B8_${BEST}_all8_ema0_full.mp4" \
  --stride 2 --max-frames 2000 --start-frame 0 2>&1 | tee -a "$LOG"

echo "ALL B8.10 DONE $(date -Iseconds) best=$BEST" | tee -a "$LOG"
