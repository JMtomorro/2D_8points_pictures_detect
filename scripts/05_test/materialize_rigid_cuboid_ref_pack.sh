#!/usr/bin/env bash
# Materialize 00_ref_rigid_cuboid_NONCOMPLIANT for git: relative symlinks + copy gitignored targets.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
REF="$ROOT/data/05_test/yolo_smoke_synth/00_ref_rigid_cuboid_NONCOMPLIANT"
ARCH="$ROOT/data/05_test/stages/_archive/pre_synth_only"
B8="$ARCH/STAGE-B8_iter_0731"

relink() {
  local link="$1" target="$2"
  rm -f "$link"
  ln -s "$target" "$link"
}

copy_tree() {
  local src="$1" dst="$2"
  rm -f "$dst"
  cp -a "$src" "$dst"
}

copy_file() {
  local src="$1" dst="$2"
  rm -f "$dst"
  cp -a "$src" "$dst"
}

cd "$REF"

# --- assets: repo-relative symlinks or small copies ---
relink assets/bbox_corners_mm.json ../../../01_mesh/current/models/bbox_corners_mm.json
relink assets/camera_calibration_README.md ../../../00_raw/camera_calibration/README.md
relink assets/head_left_camera_selfcalib_provisional.yaml ../../../00_raw/camera_calibration/head_left_3248x2464_selfcalib_provisional.yaml
relink assets/detector_b1c_mix_best.pt ../../../04_train/yolo_action4_b1c_mix/weights/best.pt
relink assets/corner_b3b_best.pt ../../../04_train/corner_heatmap_v2_resnet_b3b_geo/best.pt
relink assets/corner_b8_12a_best.pt ../../../04_train/corner_heatmap_v3_b8_12a_from11a/best.pt
# archive-only weight: copy if present
if [[ -f "$ROOT/data/04_train/_archive/pre_synth_only/corner_heatmap_v3_b8_hard_pad120/best.pt" ]]; then
  copy_file "$ROOT/data/04_train/_archive/pre_synth_only/corner_heatmap_v3_b8_hard_pad120/best.pt" assets/corner_b8_hard_pad120_best.pt
fi
rm -f assets/head_left_rgb_raw.mp4
cat > assets/PLACE_TEST_VIDEO.md <<'EOF'
# 测试视频（需自行放置）

将考核包解压后的视频放到：

```text
data/00_raw/test_video/head_left_rgb_raw.mp4
```

复现刚体长方体时，`RUN.md` 使用 `$REF/assets/head_left_rgb_raw.mp4`；可先建软链：

```bash
ln -sf ../../../00_raw/test_video/head_left_rgb_raw.mp4 assets/head_left_rgb_raw.mp4
```
EOF

# --- code: relative symlinks into scripts/ ---
for f in infer_crop_pose.py run_video_cube_overlay.py compare_bb8_overnight.py run_video_rigid_box.py evaluate_pnp.py evaluate_pnp_permutation.py; do
  relink "code/$f" "../../../../scripts/05_test/$f"
done

# --- docs: relative symlinks into md记录文档 / H1 ---
relink docs/01_规划_0730稳定立体八角框攻坚.md ../../../../md记录文档/规划/0730稳定立体八角框攻坚.md
relink docs/02_规划_0730晚上过夜训练.md ../../../../md记录文档/规划/0730晚上过夜训练.md
relink docs/03_日记_0730.md ../../../../md记录文档/日记/0730.md
relink docs/04_质疑_0730主线收缩与目标边界.md ../../../../md记录文档/质疑/0730主线收缩与目标边界质疑.md
relink docs/05_规划_0731目标冻结_二维角点_降级刚体.md ../../../../md记录文档/规划/0731目标冻结_二维角点检测.md
relink docs/06_process_STAGE-B7_相机内参与刚体复测.md ../../../../md记录文档/process/STAGE-B7_相机内参问题与现有视频自标定.md
relink docs/07_process_STAGE-B8_刚体仅演示.md ../../../../md记录文档/process/STAGE-B8_二维角点检测猛攻.md
relink docs/08_process_主线进度总览.md ../../../../md记录文档/process/主线进度总览.md
relink docs/09_日记_0731.md ../../../../md记录文档/日记/0731.md
relink docs/10_合规_0731模型数据与许可审计.md ../../../../md记录文档/合规/0731模型数据与许可审计.md
relink docs/H1_delivery副本_0730稳定立体八角框攻坚.md ../../../../Mycode/H1_delivery/01_design_docs/0730稳定立体八角框攻坚.md

# --- related_geo_assign ---
relink related_geo_assign/eval_geo_assign.py ../../../../scripts/05_test/eval_geo_assign.py
relink related_geo_assign/geo_assign_corners.py ../../../../scripts/05_test/geo_assign_corners.py
relink related_geo_assign/0731迭代B8.1-B8.11.md ../../../../md记录文档/规划/0731迭代B8.1-B8.11.md
copy_file "$B8/COMPARE_B8.3_geo_assign.json" related_geo_assign/COMPARE_B8.3_geo_assign.json
copy_file "$B8/VIEW_B8_geo_rigid_ema0_full.json" related_geo_assign/VIEW_B8_geo_rigid_ema0_full.json
copy_file "$B8/VIEW_B8_geo_rigid_ema0_full.mp4" related_geo_assign/VIEW_B8_geo_rigid_ema0_full.mp4

# --- top-level demo videos (stages/ is gitignored) ---
for v in VIEW_B5_rigid_box VIEW_B5_rigid_gate VIEW_B5_rigid_gate_pad1.20 VIEW_B5_raw_corners VIEW_B5_glb_rigid_gate; do
  copy_file "$ARCH/STAGE-B5_rigid_audit/$v.mp4" "$v.mp4"
done
copy_file "$ARCH/STAGE-B5_rigid_audit/VIEW_B5_raw_vs_rigid_montage.jpg" VIEW_B5_raw_vs_rigid_montage.jpg
relink VIEW_smoke.mp4 VIEW_B5_rigid_box.mp4

# --- metrics ---
mkdir -p metrics
copy_file "$B8/VIEW_B8_demo_rigid_gate_hardft_full.mp4" VIEW_B8_demo_rigid_gate_hardft_full.mp4
copy_file "$B8/VIEW_B8_demo_rigid_gate_hardft_full.json" metrics/VIEW_B8_demo_rigid_gate_hardft_full.json
if [[ -f "$ROOT/data/05_test/_archive/runtime_logs_0806/ema0_and_rigid_demo.log" ]]; then
  copy_file "$ROOT/data/05_test/_archive/runtime_logs_0806/ema0_and_rigid_demo.log" metrics/ema0_and_rigid_demo.log
fi
for j in VIEW_B5_rigid_gate_pad1.20 VIEW_B5_glb_rigid_gate COMPARE_B5_stage0_2_3_rigid_plan; do
  if [[ -f "$ARCH/STAGE-B5_rigid_audit/$j.json" ]]; then
    copy_file "$ARCH/STAGE-B5_rigid_audit/$j.json" "metrics/$j.json"
  fi
done

# --- full B5 audit subtree (videos + json; skip huge intermediates if any) ---
copy_tree "$ARCH/STAGE-B5_rigid_audit" STAGE-B5_rigid_audit

echo "Materialized: $REF"
