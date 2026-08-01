#!/usr/bin/env bash
# B8.11: channel exclusivity + continue from B8.10b (best hard localization)
set -euo pipefail
cd /home/shennanfeng/Desktop/3D-vision_project
source scripts/activate_hccepose.sh
MANIFEST=data/03_network/bb8_v3_b8_spaced_mix_pad120/manifest.jsonl
INIT10B=data/04_train/corner_heatmap_v3_b8_10b_unfreeze/best.pt
INIT8B=data/04_train/corner_heatmap_v3_b8_8b_vis_strong/best.pt
INIT=data/04_train/corner_heatmap_v3_b8_spaced_ft/best.pt
REAL=data/03_network/bb8_v3_b8_spaced_mix_pad120/real_only_manifest.jsonl
DET=data/04_train/yolo_action4_b1c_mix/weights/best.pt
VID=data/00_raw/test_video/head_left_rgb_raw.mp4
LOG=data/05_test/_runtime/B8.11_runner.log
mkdir -p data/05_test/_runtime
exec 9>"data/05_test/_runtime/B8.11.lock"
flock -n 9 || { echo "another B8.11 runner holds the lock"; exit 1; }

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

COMMON=(
  --epochs 35 --batch-size 8 --heatmap-size 64 --sigma 2.4
  --real-sample-weight 16 --coord-weight 5
  --synth-vis-weight 0 --strong-aug --seed 20260731
  --vis-weight 0.5 --invis-hm-weight 0.15 --drop-vis-p 0.15
)

# 11a: from 10b, exclusivity 0.5, hard_focus, freeze
run_one b8_11a_excl \
  --init-ckpt "$INIT10B" --exp-name B8.11a \
  --hypothesis "from10b; excl=0.5; hard_focus; freeze" \
  "${COMMON[@]}" --learning-rate 1.5e-4 --backbone-lr 1.5e-5 \
  --hard-sample-weight 5.0 --topo-weight 1.0 --excl-weight 0.5 \
  --select-mode hard_focus --freeze-backbone

# 11b: stronger exclusivity
run_one b8_11b_excl_strong \
  --init-ckpt "$INIT10B" --exp-name B8.11b \
  --hypothesis "from10b; excl=1.2; topo=1.5; hard_focus" \
  "${COMMON[@]}" --learning-rate 1.5e-4 --backbone-lr 1.5e-5 \
  --hard-sample-weight 5.0 --topo-weight 1.5 --excl-weight 1.2 \
  --select-mode hard_focus --freeze-backbone

# 11c: continue 10b unfreeze + mild excl
run_one b8_11c_unfreeze_excl \
  --init-ckpt "$INIT10B" --exp-name B8.11c \
  --hypothesis "from10b; unfreeze; excl=0.75; hard_focus" \
  "${COMMON[@]}" --learning-rate 8e-5 --backbone-lr 8e-6 \
  --hard-sample-weight 5.0 --topo-weight 1.2 --excl-weight 0.75 \
  --select-mode hard_focus

# 11d: from 8b+excl (identity 50% lineage) with hard_focus
run_one b8_11d_from8b_excl \
  --init-ckpt "$INIT8B" --exp-name B8.11d \
  --hypothesis "from8b; excl=0.8; unfreeze tiny; hard_focus" \
  "${COMMON[@]}" --learning-rate 1e-4 --backbone-lr 1e-5 \
  --hard-sample-weight 5.0 --topo-weight 1.2 --excl-weight 0.8 \
  --select-mode hard_focus

python scripts/05_test/eval_corner_vis_compare.py \
  --manifest "$REAL" \
  --output data/05_test/COMPARE_B8.11_exclusivity.json \
  --ckpts \
    spaced_ft="$INIT" \
    B8.8b="$INIT8B" \
    B8.10b="$INIT10B" \
    B8.11a=data/04_train/corner_heatmap_v3_b8_11a_excl/best.pt \
    B8.11b=data/04_train/corner_heatmap_v3_b8_11b_excl_strong/best.pt \
    B8.11c=data/04_train/corner_heatmap_v3_b8_11c_unfreeze_excl/best.pt \
    B8.11d=data/04_train/corner_heatmap_v3_b8_11d_from8b_excl/best.pt \
  2>&1 | tee -a "$LOG"

python3 - <<'PY' 2>&1 | tee -a "$LOG"
import json
from pathlib import Path
c=json.loads(Path('data/05_test/COMPARE_B8.11_exclusivity.json').read_text())
print('name | hard_m/non | spaced_m/non | real_val m/non')
best=None; key=None
for k,v in c.items():
    hh=v.get('real_hard_holdout',{}); sh=v.get('real_spaced_holdout',{}); rv=v.get('real_val',{})
    print(f"{k:10} | {hh.get('mean'):.1f}/{hh.get('non'):.0%} | {sh.get('mean'):.1f}/{sh.get('non'):.0%} | {rv.get('mean'):.1f}/{rv.get('non'):.0%}")
    if str(k).startswith('B8.11'):
        kk=(hh.get('non',1.0), hh.get('mean',999.0), rv.get('mean',999.0))
        if key is None or kk < key:
            key=kk; best=k
Path('data/05_test/_runtime/B8.11_best_name.txt').write_text((best or 'B8.11a')+'\n')
print('BEST', best)
PY

BEST=$(cat data/05_test/_runtime/B8.11_best_name.txt)
case "$BEST" in
  B8.11a) CKPT=data/04_train/corner_heatmap_v3_b8_11a_excl/best.pt ;;
  B8.11b) CKPT=data/04_train/corner_heatmap_v3_b8_11b_excl_strong/best.pt ;;
  B8.11c) CKPT=data/04_train/corner_heatmap_v3_b8_11c_unfreeze_excl/best.pt ;;
  B8.11d) CKPT=data/04_train/corner_heatmap_v3_b8_11d_from8b_excl/best.pt ;;
  *) CKPT=data/04_train/corner_heatmap_v3_b8_11a_excl/best.pt ;;
esac

python scripts/05_test/run_video_cube_overlay.py \
  --video "$VID" --detector "$DET" --corner-ckpt "$CKPT" \
  --corner-decoder local_softargmax --crop-padding 1.20 \
  --draw-mode corners --ema 0 --vis-draw-mode all \
  --output "data/05_test/VIEW_B8_${BEST}_all8_ema0_full.mp4" \
  --stride 2 --max-frames 2000 --start-frame 0 2>&1 | tee -a "$LOG"

# Also always keep 10b all8 as reference (already exists)
echo "ALL B8.11 DONE $(date -Iseconds) best=$BEST" | tee -a "$LOG"
