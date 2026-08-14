# G1 HCCEPose 调研与冒烟报告

> 2026-08-07 18:42  
> 规划：`md记录文档/规划/0807_规划.md` §G1  
> 判定：**方案 B**（复刻 HCCEPose/BOP 渲染协议；本机无 BlenderProc/`bpy`/`kasal`）

---

## 1. 做了什么

1. `git clone --depth 1 https://github.com/WangYuLin-SEU/HCCEPose.git` → `/home/sjm/桌面/3D_rebuild/开源代码/HCCEPose`
2. 解压 `bop_toolkit.zip`、`blenderproc.zip`
3. 通读渲染入口 `s2_p1_gen_pbr_data.py` + `s2_p1_gen_pbr_data.sh` + README_CN 环境要求
4. 本机探测：`bpy` / `kasal` / `blenderproc` 均不可 import → **无法走方案 A**
5. 方案 B 冒烟：独立 Blender 4.2.8 + 官方 `obj_000001.ply` + `bbox_corners_mm.json`，按 BOP 布局渲 **24** 帧并投影 8 角点 QA

脚本：`scripts/03_network/render_g1_hccepose_smoke.py`

---

## 2. HCCEPose 官方渲染协议（G2 必须对齐）

| 项 | 官方做法 |
|---|---|
| 引擎 | BlenderProc2 改写；`bproc.init()` + Cycles GPU |
| 调用方式 | `s2_p1_gen_pbr_data.sh` **按 scene 循环调 Python**（规避 BlenderProc 内存泄漏） |
| 数据集布局 | BOP：`<dataset>/models/obj_XXXXXX.ply` + `models_info.json` + `camera.json`；输出 `train_pbr/` |
| 单位 | `load_bop_objs(..., mm2m=True)` |
| 房间 | 5 平面（地板+四面墙）+ **CC0Textures** 随机材质 |
| 光照 | 发光平面 emission∈[3,6] + shell 采样点光源（r∈[1,1.5]，elev∈[5°,89°]） |
| 物体位姿 | `sample_poses` + **刚体物理仿真**落稳（3–10s） |
| 相机 | shell（r∈[0.3,1.2]，elev∈[5°,89°]）+ look-at POI + 平面内旋转 ±π；每 scene **20** 帧 |
| 输出 | `write_bop`：rgb JPEG + depth + `scene_gt.json` / `scene_camera.json` |
| 材质抖动 | Roughness/Specular ∈[0,1] |

前置流水线（官方）：`s1_p1` 中心化 PLY → `s1_p2` 对称性 → `s1_p3` 写 `models_info.json`；`s2_p0` 下 CC0 纹理。

**方案 A 阻塞原因（本机）：**

- 需要 `pip install bpy==3.6.0` + 完整 BlenderProc 环境 + `kasal-6d` + EGL 驱动栈
- 当前可用环境（`mvpainter` 等）均无 `bpy`/`kasal`
- 项目已有可用 Blender 二进制：`开源代码/hunyuan_workspace/tools/blender/blender`（4.2.8）

考核叙事口径：**「复刻 HCCEPose 的 BOP/PBR 渲染协议（方案 B），因本机缺少 BlenderProc/`bpy`/`kasal` 完整栈；协议参数与输出格式对齐官方脚本。」**

---

## 3. 方案 B 冒烟结果

| 项 | 值 |
|---|---|
| 请求帧数 | 24 |
| 成功 RGB | **24 / 24** |
| 角点在图内比例均值 | **1.0** |
| 分辨率 / 内参 | 640×480；fx≈572.4 fy≈573.6（与 HCCEPose 默认 `camera.json` 一致） |
| mesh | `obj_000001.ply`（mm，Blender 内 ×0.001） |
| 角点 schema | `bbox_corners_mm.json`（70.5×32.8×44.2） |
| 输出 | `data/02_synthetic/g1_hccepose_bop_smoke/train_pbr/000000/` |
| QA | `_runtime/31_hccepose_survey/qa/*_gt.jpg`（黄线=GT 长方体） |

**目检**：抽查 f00000 / f00005 / f00012，黄线长方体紧贴机身，角点编号与 schema 一致 → **位姿真值链路正确**。

与官方差异（冒烟刻意简化，G2 要补）：

- 无 CC0 纹理 / 无多物体堆叠 / 无物理落体（物体每帧轻抖动）
- EEVEE 16 sample（非 Cycles 50）——速度优先；G2 可升 Cycles 或保持 EEVEE+更强域随机
- 无 depth 写出（G2 角点监督不强制 depth；可见性可用光栅或简化遮挡启发式）

---

## 4. G1 验收对照

| 规划要求 | 结果 |
|---|---|
| clone HCCEPose | ✓ |
| 判定 A/B | **B**（有证据） |
| ≥20 张带位姿真值 | **24** |
| 8 角点投影目检贴合 | ✓ QA 目录 |

**G1 PASS → 可进 G2。**

---

## 5. 交给 G2 的明确规格（防再偏航）

1. **输入分布**：全图 BOP 风格渲染 → 方形 **256×256** DZI crop（检测框抖动），**不是** P3 腕带 256×320 warp。
2. **GT**：仅 `bbox_corners_mm.json` 投影；`corner_valid` 标出框/遮挡。
3. **val**：留出方位角扇区 + 留出背景组（禁止随机切分假门禁）。
4. **规模**：先 1000 冒烟，再扩到 6000 + 10% 负样本。
5. **域随机**：补 CC0/牛仔/皮肤/网格贴图、手臂遮挡、模糊/JPEG（对齐规划 §G2）。
6. **渲染器**：继续方案 B（本脚本骨架扩展）；若后续装上 BlenderProc 再评估切回 A，不阻塞主线。

---

## 6. 路径速查

```text
HCCEPose 仓库:   /home/sjm/桌面/3D_rebuild/开源代码/HCCEPose
官方渲染入口:     s2_p1_gen_pbr_data.py / .sh
本冒烟脚本:       scripts/03_network/render_g1_hccepose_smoke.py
BOP 工作区:       data/02_synthetic/g1_hccepose_bop_smoke/
QA / summary:     data/05_test/_runtime/31_hccepose_survey/
日志:             logs/g1_smoke.log
```
