#!/usr/bin/env bash
# B8.12: after spaced re-label, remarge mix + continue from B8.11a
# Usage:
#   1) label remaining crops into real_corner_spaced_labels.json
#   2) bash scripts/05_test/run_b8_12_spaced_relabel.sh
set -euo pipefail
cd /home/shennanfeng/Desktop/3D-vision_project
source scripts/activate_hccepose.sh

LAB=data/05_test/real_corner_spaced_labels.json
N=$(python3 - <<'PY'
import json
from pathlib import Path
print(len(json.loads(Path('data/05_test/real_corner_spaced_labels.json').read_text())))
PY
)
echo "spaced labels count=$N (was 21)"
if [[ "$N" -le 21 ]]; then
  echo "ERROR: no new labels beyond 21. Finish labeling first."
  echo "  python scripts/05_test/manual_label_corners.py \\"
  echo "    --crops data/05_test/real_corner_indep_spaced_crops \\"
  echo "    --list data/05_test/real_corner_spaced_todo_remaining39_priority.txt \\"
  echo "    --output data/05_test/real_corner_spaced_labels.json \\"
  echo "    --cheat-sheet data/05_test/VIEW_BB8_real_id_panel.jpg"
  exit 1
fi

LOG=data/05_test/_runtime/B8.12_runner.log
mkdir -p data/05_test/_runtime
exec 9>"data/05_test/_runtime/B8.12.lock"
flock -n 9 || { echo "B8.12 lock held"; exit 1; }

echo "===== MERGE $(date -Iseconds) =====" | tee "$LOG"
python scripts/03_network/merge_b8_spaced_into_mix.py \
  --labels "$LAB" \
  --todo-list data/05_test/real_corner_spaced_todo_remaining39.txt \
  --output data/03_network/bb8_v3_b8_spaced_mix_pad120_v2 \
  --holdout-frames 5 \
  --force 2>&1 | tee -a "$LOG"

MANIFEST=data/03_network/bb8_v3_b8_spaced_mix_pad120_v2/manifest.jsonl
REAL=data/03_network/bb8_v3_b8_spaced_mix_pad120_v2/real_only_manifest.jsonl
INIT11A=data/04_train/corner_heatmap_v3_b8_11a_excl/best.pt
INIT8B=data/04_train/corner_heatmap_v3_b8_8b_vis_strong/best.pt
INIT=data/04_train/corner_heatmap_v3_b8_spaced_ft/best.pt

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
  --real-sample-weight 18 --hard-sample-weight 5.0
  --coord-weight 5 --topo-weight 1.2
  --vis-weight 0.5 --invis-hm-weight 0.15 --excl-weight 0.5
  --synth-vis-weight 0 --drop-vis-p 0.15
  --select-mode hard_focus --strong-aug --seed 20260731
)

run_one b8_12a_from11a \
  --init-ckpt "$INIT11A" --exp-name B8.12a \
  --hypothesis "new spaced labels; from11a; hard_focus+excl" \
  "${COMMON[@]}" --learning-rate 1.5e-4 --backbone-lr 1.5e-5 --freeze-backbone

run_one b8_12b_from8b \
  --init-ckpt "$INIT8B" --exp-name B8.12b \
  --hypothesis "new spaced labels; from8b identity lineage; unfreeze tiny" \
  "${COMMON[@]}" --learning-rate 1e-4 --backbone-lr 1e-5

run_one b8_12c_from_spaced \
  --init-ckpt "$INIT" --exp-name B8.12c \
  --hypothesis "new spaced labels; from spaced_ft; freeze" \
  "${COMMON[@]}" --learning-rate 2e-4 --backbone-lr 2e-5 --freeze-backbone

python scripts/05_test/eval_corner_vis_compare.py \
  --manifest "$REAL" \
  --output data/05_test/COMPARE_B8.12_spaced_relabel.json \
  --ckpts \
    spaced_ft="$INIT" \
    B8.8b="$INIT8B" \
    B8.11a="$INIT11A" \
    B8.12a=data/04_train/corner_heatmap_v3_b8_12a_from11a/best.pt \
    B8.12b=data/04_train/corner_heatmap_v3_b8_12b_from8b/best.pt \
    B8.12c=data/04_train/corner_heatmap_v3_b8_12c_from_spaced/best.pt \
  2>&1 | tee -a "$LOG"

python3 - <<'PY' 2>&1 | tee -a data/05_test/_runtime/B8.12_runner.log
import json
from pathlib import Path
c=json.loads(Path('data/05_test/COMPARE_B8.12_spaced_relabel.json').read_text())
print('name | hard_m/non | spaced_m/non | real_val m/non')
best=None; key=None
for k,v in c.items():
    hh=v.get('real_hard_holdout',{}); sh=v.get('real_spaced_holdout',{}); rv=v.get('real_val',{})
    print(f"{k:10} | {hh.get('mean'):.1f}/{hh.get('non'):.0%} | {sh.get('mean'):.1f}/{sh.get('non'):.0%} | {rv.get('mean'):.1f}/{rv.get('non'):.0%}")
    if str(k).startswith('B8.12'):
        kk=(hh.get('non',1), hh.get('mean',999), rv.get('mean',999))
        if key is None or kk<key: key=kk; best=k
Path('data/05_test/_runtime/B8.12_best_name.txt').write_text((best or 'B8.12a')+'\n')
print('BEST', best)
PY

BEST=$(cat data/05_test/_runtime/B8.12_best_name.txt)
case "$BEST" in
  B8.12a) CKPT=data/04_train/corner_heatmap_v3_b8_12a_from11a/best.pt ;;
  B8.12b) CKPT=data/04_train/corner_heatmap_v3_b8_12b_from8b/best.pt ;;
  B8.12c) CKPT=data/04_train/corner_heatmap_v3_b8_12c_from_spaced/best.pt ;;
  *) CKPT=data/04_train/corner_heatmap_v3_b8_12a_from11a/best.pt ;;
esac

python scripts/05_test/run_video_cube_overlay.py \
  --video data/00_raw/test_video/head_left_rgb_raw.mp4 \
  --detector data/04_train/yolo_action4_b1c_mix/weights/best.pt \
  --corner-ckpt "$CKPT" \
  --corner-decoder local_softargmax --crop-padding 1.20 \
  --draw-mode corners --ema 0 --vis-draw-mode all \
  --output "data/05_test/VIEW_B8_${BEST}_all8_ema0_full.mp4" \
  --stride 2 --max-frames 2000 --start-frame 0 2>&1 | tee -a "$LOG"

echo "ALL B8.12 DONE $(date -Iseconds) best=$BEST labels=$N" | tee -a "$LOG"
