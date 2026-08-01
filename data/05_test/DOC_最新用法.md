# 最新用法（0801 · 结果已分仓到 result/）

环境：

```bash
cd /home/shennanfeng/Desktop/3D-vision_project
source scripts/activate_hccepose.sh
```

> **主验收：** RGB → YOLO crop → 8×heatmap → **2D 八角点**（始终画 8 点）。不要 PnP / 不要标定。  
> **目录：** 视频 → `data/05_test/result/video/`；图 → `result/picture/`；指标 → `result/metrics/`；标注 → `labels/`  
> **一眼入口：** [`result/CURRENT.md`](result/CURRENT.md)

## 1. soft-face v1.4 交付

```bash
python scripts/05_test/run_video_cube_overlay.py \
  --video data/00_raw/test_video/head_left_rgb_raw.mp4 \
  --detector data/04_train/yolo_action4_b1c_mix/weights/best.pt \
  --corner-ckpt data/04_train/corner_heatmap_v3_b8_12a_from11a/best.pt \
  --corner-decoder local_softargmax \
  --crop-padding 1.20 \
  --draw-mode corners \
  --vis-draw-mode all \
  --ema 0 \
  --soft-face \
  --soft-face-version v1.4 \
  --soft-face-e-temporal 0.0 \
  --output data/05_test/result/video/VIEW_B9_B8.12a_softface_all8_ema0_full.mp4 \
  --stride 2 --max-frames 2000 --start-frame 0
```

冻结：`stages/STAGE-B9_softface_v1.4_frozen/`  
指标板：`result/metrics/COMPARE_B9_softface_v1_board.json`

## 2. B9.1 试验交付（T3.4 + det-gate + 参考形状 + S9.0 H1）

```bash
python scripts/05_test/run_video_cube_overlay.py \
  --video data/00_raw/test_video/head_left_rgb_raw.mp4 \
  --detector data/04_train/yolo_action4_b1c_mix/weights/best.pt \
  --corner-ckpt data/04_train/corner_heatmap_v3_b8_12a_from11a/best.pt \
  --corner-decoder local_softargmax --crop-padding 1.20 \
  --draw-mode corners --vis-draw-mode all --ema 0 \
  --temporal-structure t3.4 \
  --ref-bank data/05_test/stages/STAGE-B9_1_temporal_trial/ref_bank_v1.json \
  --reliability-calib data/05_test/stages/STAGE-B9_1_temporal_trial/reliability_calibration.json \
  --det-evidence-gate --det-evidence-topk 5 \
  --det-evidence-min-peak 0.40 --det-evidence-min-score 0.18 \
  --family-hysteresis h1 \
  --output data/05_test/result/video/VIEW_B9_1_T3.4_H1_full.mp4 \
  --stride 2 --max-frames 1425 --start-frame 0
```

冻结：`stages/STAGE-B9_1_T3.4_H1_frozen/`  
对照（无迟滞）：去掉 `--family-hysteresis` 或设 `off` → T3.4

## 3. 现成结果（优先打开这些）

| 路径 | 用途 |
|------|------|
| `result/video/VIEW_B9_1_T3.4_H1_full.mp4` | B9.1 当前试验（S9.0 H1） |
| `result/video/VIEW_B9_1_T3.4_ref_full.mp4` | T3.4 对照 |
| `result/video/VIEW_B9_B8.12a_softface_v14_all8_ema0_full.mp4` | soft-face 交付 |
| `result/picture/CONTACT_S9_0_T34_vs_H1.jpg` | S9.0 接触表 |
| `result/picture/VIEW_BB8_real_id_panel.jpg` | 编号 cheat sheet |
| `result/metrics/COMPARE_S9_0.json` | H0/H1/H2 闸门板 |

## 4. 标注（labels/）

```bash
python scripts/05_test/manual_label_corners.py \
  --crops data/05_test/labels/real_corner_indep_spaced_crops \
  --list data/05_test/labels/real_corner_spaced_todo_remaining39_priority.txt \
  --output data/05_test/labels/real_corner_spaced_labels.json \
  --cheat-sheet data/05_test/result/picture/VIEW_BB8_real_id_panel.jpg
```

外层仍有同名软链（如 `data/05_test/real_corner_labels.json` → `labels/...`），旧命令一般仍可用。

标签契约：`data/03_network/bb8_b9_label_contract_v1/`


## 5. S9 飞跃开工（schema 已签字）

状态：`stages/STAGE-S9_temporal_conditioned/STATUS.md`

Objectness 纠标：

```bash
python scripts/05_test/audit_objectness_crops.py \
  --manifest data/03_network/bb8_s9_amodal_sequence_v1/objectness_v1/manifest.jsonl \
  --pending-only
```

Amodal batch1（30）：

```bash
python scripts/05_test/label_amodal_crops.py \
  --crops data/05_test/labels/amodal_batch1_crops \
  --list  data/05_test/labels/amodal_batch1_crops/todo_batch1.txt \
  --meta  data/05_test/labels/amodal_batch1_crops/meta_batch1.json \
  --output data/05_test/labels/amodal_sequences_v1.json \
  --cheat-sheet data/05_test/result/picture/VIEW_BB8_real_id_panel.jpg
```

