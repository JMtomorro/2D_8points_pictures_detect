# 刚体标准长方体（PnP 投影框）— 历史参考包

> **角色：** 观感 / 方法参考，非 SYNTH-ONLY 合规 best，也**不能**代替 2D 角点验收尺子。  
> **办法：** YOLO 检测 → crop → BB8 角点 → `solvePnP` 对齐 **固定尺寸 AABB 长方体** → `projectPoints` 画 8 角立体框。

本目录是入口枢纽：视频与 `STAGE-B5_rigid_audit/` 为**实体副本**（可 git）；`code/`、`docs/`、`assets/*.pt` 多为**相对软链**指向仓库内脚本与权重。测试视频见 `assets/PLACE_TEST_VIDEO.md`。

---

## 目录地图

| 路径 | 内容 |
|------|------|
| `VIEW_*.mp4` / `VIEW_smoke.mp4` | 主结果视频（先看这些） |
| `STAGE-B5_rigid_audit/` | B5 完整产物（四模式 + pad 消融 + stage0） |
| `code/` | 主脚本与依赖 |
| `docs/` | 规划 / 日记 / process / 质疑（按阅读顺序编号） |
| `assets/` | 3D 八角、相机 YAML、输入视频、历史权重 |
| `metrics/` | 关键 JSON / 日志 |
| `related_geo_assign/` | 相邻：几何赋号（非整框投影交付） |
| `RUN.md` | 复现命令 |
| `STATUS.md` | 一页摘要 |

---

## 先看视频

| 文件 | 说明 |
|------|------|
| `VIEW_B5_rigid_box.mp4` | `mode=rigid`：标准刚体长方体投影 |
| `VIEW_B5_rigid_gate.mp4` | `mode=rigid_gate`：刚体 + 重投影门控 |
| `VIEW_B5_rigid_gate_pad1.20.mp4` | pad 消融优选 |
| `VIEW_B8_demo_rigid_gate_hardft_full.mp4` | B8 演示刚体门控（全长） |
| `VIEW_B5_raw_corners.mp4` | 对照：raw 八点连线（非刚体） |
| `VIEW_B5_glb_rigid_gate.mp4` | GLB 权重 + rigid_gate |
| `VIEW_B5_raw_vs_rigid_montage.jpg` | raw vs rigid 拼图 |

完整副本与中间产物：`STAGE-B5_rigid_audit/`。

---

## 代码（`code/`）

| 文件 | 角色 |
|------|------|
| **`run_video_rigid_box.py`** | **主入口**：`raw` / `raw_ema` / `rigid` / `rigid_gate` / `rigid_track` |
| `infer_crop_pose.py` | 角点网络与 decode（被主脚本 import） |
| `run_video_cube_overlay.py` | 对照：raw 八点连线叠加 |
| `evaluate_pnp.py` | PnP 评测 |
| `evaluate_pnp_permutation.py` | PnP 置换诊断 |
| `compare_bb8_overnight.py` | 过夜对照（含 `video_mode=rigid_gate`） |

仓库真源：`scripts/05_test/`（此处仅软链）。

---

## 文档（`docs/`，建议阅读顺序）

1. `01_规划_0730稳定立体八角框攻坚.md` — **主规划**（阶段 2 = PnP 刚体投影）
2. `03_日记_0730.md` — 当日结果与 `VIEW_B5_*` 对照表
3. `04_质疑_0730主线收缩与目标边界.md` — 为什么走刚体视频主线
4. `02_规划_0730晚上过夜训练.md` — 过夜协议（`display=rigid_gate`）
5. `06_process_STAGE-B7_相机内参与刚体复测.md` — K / 畸变与脚本缺口
6. `05_规划_0731目标冻结_二维角点_降级刚体.md` — **正式验收改回 2D**；刚体降为演示
7. `07_process_STAGE-B8_刚体仅演示.md` — 演示视频路径
8. 其余：`08` 主线总览、`09` 日记 0731、`10` 合规审计

---

## 资产（`assets/`）

| 文件 | 用途 |
|------|------|
| `bbox_corners_mm.json` | 固定 AABB 八个 3D 角（PnP 物体点） |
| `head_left_camera_selfcalib_provisional.yaml` | 自标定 K（临时；脚本历史曾忽略畸变） |
| `head_left_rgb_raw.mp4` | 测试视频 |
| `detector_b1c_mix_best.pt` | B5/B8 时代检测器 |
| `corner_b3b_best.pt` | B5 主角点权重 |
| `corner_b8_hard_pad120_best.pt` | B8 hardft 演示用角点 |
| `corner_b8_12a_best.pt` | 后期 B8.12a（若复跑演示可换） |

---

## 边界提醒

- 无可靠标定 K 时，`reproj` 只是自洽残差，**不是**毫米级位姿精度。
- 老师 0731 澄清后：主验收 = **2D 固定编号八角点**；本包只作「看起来成标准长方体」的历史方法参考。
- 不要与 `00_ref_b8_12a_all8_wireframe_*`（2D 线框）或 H1（时序迟滞）混淆。
