> ⚠️ **0804 历史归档**：本文写于「允许真实域适配」旧口径下。老师已明确训练不得使用实拍；正式主线见 `md记录文档/日记/0804.md`。本文已拷贝至 `md记录文档/历史归档_0804_HISTORICAL_REAL_ADAPT/`，仅作历史参考。

# H1 交付包（T3.4 + Family Hysteresis）

> **结论：是的——当前交付 level 就是 H1。**  
> 全片指标：**cross = 2.202**，**corner_step_mean = 35.20**  
> 主视频：`07_results/full/VIEW_B9_1_T3.4_H1_full.mp4`

本目录把「能复现 / 能审计 / 能交接」的 H1 相关设计、代码、配置、权重、训练过程、中间阶段、最终结果集中归档。  
打包脚本：`scripts/05_test/pack_h1_delivery_to_mycode.sh`（可再次运行刷新）。

---

## 0. 一句话定义

```text
H1 = YOLO(b1c) + B8.12a(local_softargmax)
    + T3.4 时序结构（ref_bank 形状先验）
    + family_hysteresis=h1
    + det-evidence-gate
    + corner EMA = 0
```

它不是「更强的角点网络」，而是 **够用的单帧老师 + 结构化时序外壳**。

---

## 1. 目录地图

| 文件夹 | 内容 |
|--|--|
| `01_design_docs/` | 规划 / 日记 / 过夜总结 / Stage README |
| `02_code/` | 推理核心、runners、角点/检测训练入口、对照工具 |
| `03_configs/` | ref_bank、reliability、H1 推理开关清单、训练 run_config |
| `04_weights/` | 交付权重 + 谱系权重（B8.11a / YOLO b1b） |
| `05_training_process/` | 训练曲线、summary、混淆矩阵、batch 可视化 |
| `05_training_data/` | B8.12a manifest/audit；YOLO data.yaml；大数据用 SYMLINK |
| `06_process_stages/` | B9.1 过夜板、T3.4 基线、S9.0 H0/H2、runtime log |
| `07_results/` | **交付结果**：全片视频/遥测 + 五桶短视频 + 对照指标 |
| `08_inputs/` | 原始测试视频（symlink） |
| `09_reproduce/` | 一键复现脚本 |
| `MANIFEST.json` | 全量文件清单 |

大体积原始数据（整段 RGB、crop 图库）用 **symlink** 指向工程内原路径，避免重复占盘；权重与交付视频为 **实拷贝**。

---

## 2. 结果怎么看（优先打开）

1. 全片：[`07_results/full/VIEW_B9_1_T3.4_H1_full.mp4`](07_results/full/VIEW_B9_1_T3.4_H1_full.mp4)
2. 指标：[`07_results/full/FINAL_H1_hyst.json`](07_results/full/FINAL_H1_hyst.json)
3. button_A：[`07_results/buckets/VIEW_button_A.mp4`](07_results/buckets/VIEW_button_A.mp4)
4. clear：[`07_results/buckets/VIEW_clear_control.mp4`](07_results/buckets/VIEW_clear_control.mp4)
5. 家族对照板：[`07_results/metrics/COMPARE_S9_0.json`](07_results/metrics/COMPARE_S9_0.json)

---

## 3. 代码分层（`02_code/`）

### 3.1 推理核心 `inference/`
| 文件 | 作用 |
|--|--|
| `run_video_cube_overlay.py` | **主 runner**：检测→角点→T3.x/H1→画线框 |
| `soft_face_temporal_v2.py` | T2/T3/T3.4 时序融合与家族迟滞逻辑 |
| `ref_shape_prior.py` | `RefShapeBank`（T3.4 固定编号形状先验） |
| `soft_face_complete.py` | 软面补全 / cross·collapse 统计 |
| `infer_crop_pose.py` | B8 角点网加载与 local_softargmax |
| `geo_assign_corners.py` | 几何编号辅助 |
| `calibrate_corner_reliability.py` | reliability 标定工具 |

### 3.2 Runners `runners/`
| 文件 | 作用 |
|--|--|
| `run_s9_0_family_hyst.sh` | **正式产出 H0/H1/H2** 的脚本（H1 由此跑出） |
| `run_b9_1_overnight.sh` | B9.1 过夜试验母脚本（通向 T3.4） |
| `activate_hccepose.sh` | 环境激活 |

### 3.3 训练 `train_corner/` / `train_detector/`
- 角点：`train_corner_heatmap_v3.py` + `run_b8_12_spaced_relabel.sh` 等 B8 谱系脚本  
- 检测：YOLO 用 ultralytics CLI（见 `03_configs/yolo_b1c_args.yaml`）；数据集路径见 `05_training_data/yolo_b1c/`

### 3.4 对照工具 `compare_tools/`
`compare_b9_1_temporal.py`、`make_b9_1_contact_sheet.py`、`eval_s10_h1_shell.py` 等。

---

## 4. 权重与谱系（`04_weights/`）

| 路径 | 角色 |
|--|--|
| `detector/best.pt` | **交付检测** YOLO action4 b1c_mix |
| `corner_b812a/best.pt` | **交付角点** B8.12a（VisNet + local_softargmax） |
| `corner_lineage_b811a/best.pt` | B8.12a 的 init（from11a） |
| `detector_lineage_b1b/best.pt` | b1c 训练的 init（若存在） |

训练配置快照：
- `03_configs/corner_b812a_run_config.json`
- `03_configs/yolo_b1c_args.yaml`
- `05_training_process/**`

---

## 5. 过程怎么走到 H1（`06_process_stages/`）

```text
B8.12a 单帧老师冻结
  → B9.1 过夜（T2/T3/T3.x / causal …）     [B9_1_overnight/]
  → T3.4 + ref_bank 成为结构基线            [T3_4_baseline/]
  → S9.0 家族迟滞对比 H0(off) / H1 / H2     [S9_0_family_hyst/]
  → 选定 H1 为交付                          [07_results/]
```

关键过程文件：
- `01_design_docs/OVERNIGHT_SUMMARY.md`
- `06_process_stages/B9_1_overnight/COMPARE_B9_1_ALL.json`
- `06_process_stages/T3_4_baseline/FINAL_T34.json`
- `07_results/metrics/COMPARE_S9_0.json`

---

## 6. 复现（`09_reproduce/`）

在工程根目录：

```bash
source scripts/activate_hccepose.sh
bash Mycode/H1_delivery/09_reproduce/run_H1_full.sh
```

或直接读冻结开关：`03_configs/H1_INFER_FLAGS.txt`。

注意：复现脚本默认调用**工程内** `scripts/05_test/run_video_cube_overlay.py`（与包内 `02_code/inference/` 同源拷贝）；若只拷贝本包到别处，需把 `02_code/inference/` 放进 `PYTHONPATH` 并改脚本路径。

---

## 7. 与后续实验的边界（S9/S10）

S9 时序网络、S10 G1/G2、Pack B **不在本交付包内**。  
它们是「冲击 H1」的实验线；截至归档日，**raw 网络尚未替换 H1 交付**。  
公平外壳对照见：`07_results/metrics/COMPARE_S10_H1_SHELL.json`。

---

## 8. 验收数字（冻结）

来自 `07_results/full/FINAL_H1_hyst.json`：

| 指标 | 值 |
|--|--|
| cross_per_inst | **2.202** |
| collapse_per_inst | 0.078 |
| corner_step_mean | **35.20** |
| family_hysteresis | h1 |
| temporal_structure | t3.4 |
| ema | 0.0 |
| processed_frames | 1425 (stride=2) |

---

## 9. 刷新本包

```bash
bash scripts/05_test/pack_h1_delivery_to_mycode.sh
```
