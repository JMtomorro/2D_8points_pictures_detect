#!/usr/bin/env bash
# Pack delivery-level H1 (T3.4 + family hysteresis) into Mycode/H1_delivery/
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
OUT="$ROOT/Mycode/H1_delivery"
STAMP="$(date -Iseconds)"

echo "[$STAMP] packing H1 → $OUT"
rm -rf "$OUT"
mkdir -p \
  "$OUT/01_design_docs" \
  "$OUT/02_code/inference" \
  "$OUT/02_code/runners" \
  "$OUT/02_code/train_corner" \
  "$OUT/02_code/train_detector" \
  "$OUT/02_code/compare_tools" \
  "$OUT/03_configs" \
  "$OUT/04_weights/detector" \
  "$OUT/04_weights/corner_b812a" \
  "$OUT/04_weights/corner_lineage_b811a" \
  "$OUT/05_training_process/detector" \
  "$OUT/05_training_process/corner_b812a" \
  "$OUT/05_training_data/corner_b812a_manifest" \
  "$OUT/06_process_stages/B9_1_overnight" \
  "$OUT/06_process_stages/T3_4_baseline" \
  "$OUT/06_process_stages/S9_0_family_hyst" \
  "$OUT/06_process_stages/runtime_logs" \
  "$OUT/07_results/full" \
  "$OUT/07_results/buckets" \
  "$OUT/07_results/metrics" \
  "$OUT/08_inputs" \
  "$OUT/09_reproduce"

cp_file() {
  local src="$1" dst="$2"
  if [[ -f "$src" ]]; then
    mkdir -p "$(dirname "$dst")"
    cp -a "$src" "$dst"
  else
    echo "WARN missing: $src" >&2
  fi
}

cp_dir_filtered() {
  local src="$1" dst="$2"
  shift 2
  mkdir -p "$dst"
  if [[ ! -d "$src" ]]; then
    echo "WARN missing dir: $src" >&2
    return 0
  fi
  local f
  for f in "$@"; do
    if [[ -e "$src/$f" ]]; then
      cp -a "$src/$f" "$dst/"
    fi
  done
}

# ---------- 01 design docs ----------
cp_file "md记录文档/规划/0731_B9参考条件化结构化时序八角点执行规划.md" "$OUT/01_design_docs/"
cp_file "md记录文档/规划/0801_B9.1局部错点与遮挡时序过夜攻坚.md" "$OUT/01_design_docs/"
cp_file "md记录文档/规划/0801_下一次飞跃瓶颈与时序条件化训练规划.md" "$OUT/01_design_docs/"
cp_file "md记录文档/日记/0731.md" "$OUT/01_design_docs/diary_0731.md"
cp_file "md记录文档/日记/0801.md" "$OUT/01_design_docs/diary_0801.md"
cp_file "data/05_test/stages/STAGE-B9_1_temporal_trial/README.md" "$OUT/01_design_docs/STAGE_B9_1_README.md"
cp_file "data/05_test/stages/STAGE-B9_1_temporal_trial/OVERNIGHT_SUMMARY.md" "$OUT/01_design_docs/"
cp_file "data/05_test/result/metrics/COMPARE_STAGE_A_mesh_ab_summary.md" "$OUT/01_design_docs/" 2>/dev/null || true

# ---------- 02 code ----------
# inference core
for f in \
  run_video_cube_overlay.py \
  soft_face_temporal_v2.py \
  soft_face_complete.py \
  ref_shape_prior.py \
  infer_crop_pose.py \
  geo_assign_corners.py \
  calibrate_corner_reliability.py
do
  cp_file "scripts/05_test/$f" "$OUT/02_code/inference/$f"
done

# runners
cp_file "scripts/05_test/run_s9_0_family_hyst.sh" "$OUT/02_code/runners/"
cp_file "scripts/05_test/run_b9_1_overnight.sh" "$OUT/02_code/runners/"
cp_file "scripts/activate_hccepose.sh" "$OUT/02_code/runners/"

# train corner (B8.12a lineage)
cp_file "scripts/03_network/train_corner_heatmap_v3.py" "$OUT/02_code/train_corner/"
cp_file "scripts/03_network/train_corner_vis_v1.py" "$OUT/02_code/train_corner/"
for f in run_b8_12_spaced_relabel.sh run_b8_11_exclusivity.sh run_b8_10_softvis_assess.sh \
         run_b8_9_hard_focus.sh run_b8_8_visibility_fix.sh; do
  cp_file "scripts/05_test/$f" "$OUT/02_code/train_corner/$f"
done

# extra design docs (2D freeze / overnight)
cp_file "md记录文档/规划/0731目标冻结_二维角点检测.md" "$OUT/01_design_docs/"
cp_file "md记录文档/规划/0730晚上过夜训练.md" "$OUT/01_design_docs/"
cp_file "md记录文档/规划/0730稳定立体八角框攻坚.md" "$OUT/01_design_docs/"

# detector dataset pointer
mkdir -p "$OUT/05_training_data/yolo_b1c" "$OUT/04_weights/detector_lineage_b1b"
cp_file "data/03_network/yolo_action4_b1c_mix/data.yaml" "$OUT/05_training_data/yolo_b1c/data.yaml"
if [[ -d data/03_network/yolo_action4_b1c_mix ]]; then
  echo "ORIGINAL_PATH=$ROOT/data/03_network/yolo_action4_b1c_mix" > "$OUT/05_training_data/yolo_b1c/DATASET_PATH.txt"
  ln -sfn "$ROOT/data/03_network/yolo_action4_b1c_mix" "$OUT/05_training_data/yolo_b1c/dataset_SYMLINK"
fi
cp_file "data/04_train/yolo_action4_b1b_mix/weights/best.pt" "$OUT/04_weights/detector_lineage_b1b/best.pt" || true

# detector: keep pointer + common yolo train if exists
if [[ -f scripts/02_yolo/train_action4_yolo.py ]]; then
  cp_file "scripts/02_yolo/train_action4_yolo.py" "$OUT/02_code/train_detector/"
fi
ls scripts/**/*yolo*train* 2>/dev/null | head -20 > "$OUT/02_code/train_detector/SOURCE_SCRIPT_CANDIDATES.txt" || true
# find yolo train script
find scripts -iname '*yolo*train*' -o -iname 'train*yolo*' 2>/dev/null | head -20 >> "$OUT/02_code/train_detector/SOURCE_SCRIPT_CANDIDATES.txt" || true

# compare / contact tools used around H1 acceptance
for f in \
  compare_b9_1_temporal.py \
  compare_b9_soft_face_vs_raw.py \
  make_b9_1_contact_sheet.py \
  eval_s10_h1_shell.py
do
  cp_file "scripts/05_test/$f" "$OUT/02_code/compare_tools/$f"
done

# ---------- 03 configs ----------
cp_file "data/05_test/stages/STAGE-B9_1_temporal_trial/ref_bank_v1.json" "$OUT/03_configs/"
cp_file "data/05_test/stages/STAGE-B9_1_temporal_trial/reliability_calibration.json" "$OUT/03_configs/"
cp_file "data/05_test/stages/STAGE-B9_1_temporal_trial/BASELINE_SEGMENTS.json" "$OUT/03_configs/"
cp_file "data/05_test/stages/STAGE-B9_1_temporal_trial/INPUT_HASHES.json" "$OUT/03_configs/"
cp_file "data/04_train/corner_heatmap_v3_b8_12a_from11a/run_config.json" "$OUT/03_configs/corner_b812a_run_config.json"
cp_file "data/04_train/yolo_action4_b1c_mix/args.yaml" "$OUT/03_configs/yolo_b1c_args.yaml"

# freeze H1 CLI recipe
cat > "$OUT/03_configs/H1_INFER_FLAGS.txt" <<'EOF'
# Delivery H1 = T3.4 temporal structure + family_hysteresis=h1 + det-evidence-gate
# corner EMA = 0 (smoothing is structural, not EMA glue)

--video data/00_raw/test_video/head_left_rgb_raw.mp4
--detector data/04_train/yolo_action4_b1c_mix/weights/best.pt
--corner-ckpt data/04_train/corner_heatmap_v3_b8_12a_from11a/best.pt
--corner-decoder local_softargmax
--crop-padding 1.20
--draw-mode corners
--ema 0
--stride 2
--temporal-structure t3.4
--ref-bank data/05_test/stages/STAGE-B9_1_temporal_trial/ref_bank_v1.json
--reliability-calib data/05_test/stages/STAGE-B9_1_temporal_trial/reliability_calibration.json
--det-evidence-gate
--det-evidence-topk 5
--det-evidence-min-peak 0.40
--det-evidence-min-score 0.18
--family-hysteresis h1
EOF

# ---------- 04 weights ----------
cp_file "data/04_train/yolo_action4_b1c_mix/weights/best.pt" "$OUT/04_weights/detector/best.pt"
cp_file "data/04_train/corner_heatmap_v3_b8_12a_from11a/best.pt" "$OUT/04_weights/corner_b812a/best.pt"
cp_file "data/04_train/corner_heatmap_v3_b8_12a_from11a/last.pt" "$OUT/04_weights/corner_b812a/last.pt"
cp_file "data/04_train/corner_heatmap_v3_b8_11a_excl/best.pt" "$OUT/04_weights/corner_lineage_b811a/best.pt"

# ---------- 05 training process ----------
cp_dir_filtered "data/04_train/yolo_action4_b1c_mix" "$OUT/05_training_process/detector" \
  args.yaml results.csv results.png \
  BoxF1_curve.png BoxP_curve.png BoxPR_curve.png BoxR_curve.png \
  confusion_matrix.png confusion_matrix_normalized.png \
  labels.jpg \
  train_batch0.jpg train_batch1.jpg train_batch1440.jpg train_batch1441.jpg train_batch1442.jpg \
  val_batch0_labels.jpg val_batch0_pred.jpg \
  val_batch1_labels.jpg val_batch1_pred.jpg \
  val_batch2_labels.jpg val_batch2_pred.jpg

cp_dir_filtered "data/04_train/corner_heatmap_v3_b8_12a_from11a" "$OUT/05_training_process/corner_b812a" \
  run_config.json summary.json history.json training_curves.png val_predictions.jsonl

# ---------- 05b training data (manifest + audit; crops may be large — copy manifest + audit + preview) ----------
cp_dir_filtered "data/03_network/bb8_v3_b8_spaced_mix_pad120_v2" "$OUT/05_training_data/corner_b812a_manifest" \
  manifest.jsonl real_only_manifest.jsonl audit.json skipped_empty.json VIEW_real_spaced_labels.jpg
# note about real_spaced_crops
if [[ -d data/03_network/bb8_v3_b8_spaced_mix_pad120_v2/real_spaced_crops ]]; then
  echo "ORIGINAL_PATH=$ROOT/data/03_network/bb8_v3_b8_spaced_mix_pad120_v2/real_spaced_crops" \
    > "$OUT/05_training_data/corner_b812a_manifest/REAL_CROPS_PATH.txt"
  echo "n_crops=$(find data/03_network/bb8_v3_b8_spaced_mix_pad120_v2/real_spaced_crops -type f | wc -l)" \
    >> "$OUT/05_training_data/corner_b812a_manifest/REAL_CROPS_PATH.txt"
  # hardlink/copy crops directory via symlink for completeness without double disk if possible
  ln -sfn "$ROOT/data/03_network/bb8_v3_b8_spaced_mix_pad120_v2/real_spaced_crops" \
    "$OUT/05_training_data/corner_b812a_manifest/real_spaced_crops_SYMLINK"
fi

# ---------- 06 process stages ----------
# overnight board summaries (not every huge mp4)
cp_dir_filtered "data/05_test/stages/STAGE-B9_1_temporal_trial" "$OUT/06_process_stages/B9_1_overnight" \
  README.md OVERNIGHT_SUMMARY.md COMPARE_B9_1_ALL.json COMPARE_static_soft_v1.json \
  DONE_S0.json DONE_S1.json DONE_S2.json DONE_S5_static.json DONE_S7_full.json \
  DONE_T2_raw_guard.json DONE_T3_multiface.json DONE_T4_causal.json DONE_T5_offline.json \
  FINAL_TRIAL_BEST.json FINAL_CAUSAL.json INPUT_HASHES.json BASELINE_SEGMENTS.json \
  ref_bank_v1.json reliability_calibration.json

# T3.4 baseline metrics (+ video if present)
T34=data/05_test/stages/STAGE-B9_1_temporal_trial/T3_4_ref_shape
if [[ -d "$T34" ]]; then
  mkdir -p "$OUT/06_process_stages/T3_4_baseline"
  for f in FINAL_T34.json FINAL_T34.jsonl; do
    cp_file "$T34/$f" "$OUT/06_process_stages/T3_4_baseline/$f"
  done
  # prefer symlink for large mp4
  if [[ -f "$T34/FINAL_T34.mp4" ]]; then
    ln -sfn "$ROOT/$T34/FINAL_T34.mp4" "$OUT/06_process_stages/T3_4_baseline/FINAL_T34.mp4"
  fi
  # bucket jsons if any
  find "$T34" -maxdepth 1 -name 'VIEW_*.json' -exec cp -a {} "$OUT/06_process_stages/T3_4_baseline/" \;
fi

# S9.0 family hyst process (H0/H1/H2 boards)
S90=data/05_test/stages/STAGE-B9_1_temporal_trial/S9_0_family_hyst
if [[ -d "$S90" ]]; then
  mkdir -p "$OUT/06_process_stages/S9_0_family_hyst"
  # copy H0_off json summaries
  if [[ -d "$S90/H0_off" ]]; then
    mkdir -p "$OUT/06_process_stages/S9_0_family_hyst/H0_off"
    find "$S90/H0_off" -maxdepth 1 -type f \( -name '*.json' -o -name '*.md' \) -exec cp -a {} "$OUT/06_process_stages/S9_0_family_hyst/H0_off/" \;
  fi
  if [[ -d "$S90/H2_hyst" ]]; then
    mkdir -p "$OUT/06_process_stages/S9_0_family_hyst/H2_hyst"
    find "$S90/H2_hyst" -maxdepth 1 -type f -name '*.json' -exec cp -a {} "$OUT/06_process_stages/S9_0_family_hyst/H2_hyst/" \;
  fi
fi

# runtime logs
if [[ -d data/05_test/_runtime/S9_0 ]]; then
  cp -a data/05_test/_runtime/S9_0/. "$OUT/06_process_stages/runtime_logs/" || true
fi

# ---------- 07 results (delivery H1) ----------
H1=data/05_test/stages/STAGE-B9_1_temporal_trial/S9_0_family_hyst/H1_hyst
cp_file "$H1/FINAL_H1_hyst.json" "$OUT/07_results/full/"
cp_file "$H1/FINAL_H1_hyst.jsonl" "$OUT/07_results/full/"
# videos: copy delivery copy + symlink stage copy note
cp_file "data/05_test/result/video/VIEW_B9_1_T3.4_H1_full.mp4" "$OUT/07_results/full/VIEW_B9_1_T3.4_H1_full.mp4"
cp_file "data/05_test/result/metrics/VIEW_B9_1_T3.4_H1_full.json" "$OUT/07_results/full/"
ln -sfn "$ROOT/$H1/FINAL_H1_hyst.mp4" "$OUT/07_results/full/FINAL_H1_hyst_STAGE_COPY.mp4"

# buckets
for name in open button_A button_B end clear_control; do
  cp_file "$H1/VIEW_${name}.mp4" "$OUT/07_results/buckets/"
  cp_file "$H1/VIEW_${name}.json" "$OUT/07_results/buckets/"
  cp_file "$H1/${name}.jsonl" "$OUT/07_results/buckets/"
done

# metrics board
for f in \
  COMPARE_S9_0.json \
  COMPARE_E3_STABLE.json \
  COMPARE_E3_FUSE.json \
  COMPARE_S9_ITERATIONS.json \
  COMPARE_S10_H1_SHELL.json \
  COMPARE_STAGE_A_mesh_ab_summary.md
do
  cp_file "data/05_test/result/metrics/$f" "$OUT/07_results/metrics/$f"
done

# ---------- 08 inputs ----------
# raw video too large to duplicate — symlink + path note
if [[ -f data/00_raw/test_video/head_left_rgb_raw.mp4 ]]; then
  ln -sfn "$ROOT/data/00_raw/test_video/head_left_rgb_raw.mp4" "$OUT/08_inputs/head_left_rgb_raw.mp4"
fi
cat > "$OUT/08_inputs/README.txt" <<EOF
Input RGB video (symlink to project raw):
  $ROOT/data/00_raw/test_video/head_left_rgb_raw.mp4

Detector / corner weights live under ../04_weights/
Ref bank / reliability under ../03_configs/
EOF

# ---------- 09 reproduce ----------
cat > "$OUT/09_reproduce/run_H1_full.sh" <<'EOF'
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
EOF
chmod +x "$OUT/09_reproduce/run_H1_full.sh"

# also keep original runner copy note
cp_file "scripts/05_test/run_s9_0_family_hyst.sh" "$OUT/09_reproduce/run_s9_0_family_hyst_ORIGINAL.sh"

echo "[$(date -Iseconds)] done packing"
