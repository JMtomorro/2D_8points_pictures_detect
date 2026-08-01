# 0729 STAGE-B4 · 双手视频复测与难帧加固

**标识：** `STAGE-B4`  
**状态：** 完成（检验记录 + 一刀加固；难帧仍需补标）  
**日期：** 2026-07-29  
**目标：** 在 `head_left` 双手视频上把「检测→crop→角点」跑通、量化、定位剩余瓶颈

## 检验设置

| 项 | 内容 |
|----|------|
| 视频 | `data/00_raw/test_video/head_left_rgb_raw.mp4`（2850 帧） |
| 抽帧 | 均匀 40 帧 → `data/05_test/head_left_eval_dense/` |
| 检测 | **B1c** `yolo_action4_b1c_mix/weights/best.pt` |
| 角点对照 | B3 / B3b / B3c（见下） |
| 真点 GT | 既有 38 crop（holdout 8） |

## 双手视频检测结果（40 帧）

| 指标 | 数值 |
|------|------|
| 有检测帧 | **40/40（100%）** |
| 双手（≥2 box） | **38/40（95%）** |
| 总检测数 | 78 |

检测已不是双手视频主瓶颈。

## 难帧根因（相对人工 8 点）

对 holdout 最差几张做了对照：

- **多数是角点 ID 混淆**（匈牙利重分配后误差明显下降），同时伴随定位偏差。
- 在占位相机内参 `K` 下，用「枚举对应 + 最小 reproj」做 ID 修复**不可靠**（会找到低 reproj 但错 ID 的解）→ 标定（B2）之前别指望后处理救 ID。
- Action4 是长方体（边长不等），立方体 24 对称也不适用。

## 加固实验

训练脚本补上 **角点同步的平面几何增强**（旋转/缩放/平移 + 原有 strong-aug）。

| 权重 | 做法 | 真点 all mean | holdout mean | 密抽帧 reproj&lt;25px |
|------|------|---------------|--------------|----------------------|
| **B3** | 原真点微调 | **11.0** | 35.2 | 36% |
| **B3b** | A6→几何增强重训 | 15.6 | **32.8** | **45%** |
| B3c | B3→短几何微调 | 12.2 | 35.9 | 28% |

**双手视频现阶段推荐角点：B3b**  
`data/04_train/corner_heatmap_v2_resnet_b3b_geo/best.pt`  
（holdout 难帧更好、密抽帧「可用角点」比例更高；易帧略逊于 B3。）

## 产物（0730 起外层整理后）

- 最新视频（唯一）：`data/05_test/b4b_dualhand_cube_overlay.mp4`
- 摘要：`data/05_test/b4b_dualhand_cube_overlay.json`、`b4_dualhand_verify_final.json`
- 直观图：`data/05_test/VIEW_B4_*.jpg`、`VIEW_B4b_cube_stills.jpg`
- 中间 dense / 旧统计：`data/05_test/stages/STAGE-B4/`
- 用法：`data/05_test/DOC_最新用法.md`
- **下一刀标注队列（优先 32 张）：**
  - 列表 `data/05_test/real_corner_hard_todo_top32.txt`
  - crop `data/05_test/real_corner_hard_todo_crops/`

```bash
# 本机没有 `python` 命令时，用 conda 环境里的解释器：
/home/shennanfeng/miniconda3/envs/hccepose/bin/python scripts/05_test/manual_label_corners.py \
  --crops data/05_test/real_corner_hard_todo_crops \
  --list data/05_test/real_corner_hard_todo_top32.txt \
  --output data/05_test/real_corner_labels.json
```

## 复现双手抽帧推理

```bash
/home/shennanfeng/miniconda3/envs/hccepose/bin/python scripts/05_test/run_detect_pose_pilot.py \
  --images data/05_test/stages/STAGE-B4/head_left_eval_dense \
  --pattern 'frame_*_full.jpg' \
  --detector data/04_train/yolo_action4_b1c_mix/weights/best.pt \
  --corner-ckpt data/04_train/corner_heatmap_v2_resnet_b3b_geo/best.pt \
  --corners-3d data/02_synthetic/train_structured_action4_v5_dual/models/bbox_corners_mm.json \
  --output data/05_test/stages/STAGE-B4/dense_runs/b1c_b3b_rerun
```

## 结论与下一刀

1. **检测：双手可用（B1c）。**  
2. **角点：B3b 略优于 B3 的难帧泛化；整体仍被少数难视角拖住。**  
3. **下一刀（按杠杆）：** 先标 top32 难帧再训 → 再 B2 标定 → 再视频门控/平滑。  
