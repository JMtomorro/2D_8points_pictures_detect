# 第二步衔接：HCCEPose 仓库检查与模型预处理

> 考核 Step 2 前置：把 Step 1 的 mesh 接到 HCCEPose 渲染链。  
> 日期：2026-07-28

> **最新状态：** 下方涉及 `triposr_view04_dimensioned`、`selected/mesh.obj`
> 和早期 `bop_action4` 的内容属于历史联调记录。当前稳定输入已经更新为
> `data/01_mesh/current/models/obj_000001.ply`，并完成 8 帧 HCCEPose
> 渲染验证。Mesh 的真实生成方法见
> [当前Action4工程Mesh生成方法详解.md](./当前Action4工程Mesh生成方法详解.md)。

---

## 质量复核更新

旧 `bop_action4` 中“只把最长边缩放到70.5 mm”的模型仅保留作历史冒烟数据，
不能直接扩展为正式训练集。新的尺寸校正候选位于：

`data/01_mesh/candidates/triposr_view04_dimensioned/`

它采用 `X=70.5、Y=32.8、Z=44.2 mm`、AABB中心原点和固定八角点顺序，
且已被 BlenderProc 成功加载渲染。最终仍需在补充实拍多视角照片后，用新
重建 mesh 重新执行同一预处理，再明确提升到
`data/02_synthetic/bop_action4/`。

---

## 1. HCCEPose 仓库可用性结论

路径：`开源代码/HCCEPose`

| 检查项 | 状态 | 说明 |
|--------|------|------|
| 核心代码 `HccePose/` | ✅ | 网络、PnP、loader 等齐全 |
| Stage 脚本 `s1_*`～`s4_*` | ✅ | 预处理 / 渲染 / YOLO / 训练测试都在 |
| `README.md` / `README_CN.md` | ✅ | 中文文档可用，优先看 CN |
| `bop_toolkit.zip` | ✅ 已解压 → `bop_toolkit/` | 读写 BOP 数据必需 |
| `blenderproc.zip` | ✅ 已解压 → `blenderproc/` | s2 渲染必需 |
| `demo-bin-picking/` 权重 demo | ❌ 未下 | **自建数据集渲染不强制**；只跑官方推理 demo 才需要 |
| 渲染 Python 环境（`bpy` / BlenderProc） | ✅ `hccepose` | PyTorch cu124 + bpy 3.6 + blenderproc；见 `HCCEPose环境说明.md` |
| CC0Textures 材质库 | ✅ 已下 | `data/02_synthetic/assets/cc0textures-512/cc0textures/`（~4962 文件） |

**结论**：仓库与渲染环境均已就绪，可直接冒烟跑 s2（建议 `SCENE_NUM=1`）。

考核里真正要临摹的是：**s1 模型预处理 → s2 BlenderProc 渲合成数据**；不必先复现整套官方 demo 权重。

---

## 2. 已完成的模型预处理（s1 等价）

从选定 mesh：

`data/01_mesh/selected/mesh.obj`

生成 BOP 风格数据集：

```
data/02_synthetic/bop_action4/
├── README_preprocess.json
└── models/
    ├── obj_000001.ply      # 中心化 + 缩放到毫米
    └── models_info.json
```

处理要点（对齐 HCCEPose `s1_p1` / `s1_p3` 意图）：

1. AABB 中心移到原点  
2. 最长边缩放到约 **70.5 mm**（Action 4 机身长度量级；可再按实物微调）  
3. 导出 `obj_000001.ply`  
4. 写入 `models_info.json`（diameter / min/max / size）

未跑官方 `s1_p1_obj_rename_center.py` 的原因：脚本依赖 `pymeshlab`，当前 `triposr` 环境未装；用 `trimesh` 做了等价预处理。

对称分析 `s1_p2`：**暂跳过**（Action 4 非旋转对称；后续若评测需要再补）。

---

## 3. s2 渲染（已冒烟）

环境 / 材质已就绪。冒烟命令（少量帧）：

```bash
bash scripts/02_synthetic_data/smoke_s2_render.sh 0
```

产出示例：`data/02_synthetic/bop_action4/train_pbr/000000/`（`rgb/`、`depth/`、`mask*`、`scene_gt.json`）。

全量渲染（默认约 50 scenes × 20 frames / 每次 python 调用；材质用完整库）：

```bash
conda activate hccepose
cd /home/shennanfeng/Desktop/3D-vision_project/开源代码/HCCEPose
./s2_p1_gen_pbr_data.sh \
  0 \
  1 \
  /home/shennanfeng/Desktop/3D-vision_project/data/02_synthetic/assets/cc0textures-512 \
  /home/shennanfeng/Desktop/3D-vision_project/data/02_synthetic/bop_action4 \
  /home/shennanfeng/Desktop/3D-vision_project/开源代码/HCCEPose/s2_p1_gen_pbr_data.py
```

可用环境变量缩小规模：`HCCE_NUM_SCENES`、`HCCE_FRAMES_PER_SCENE`、`HCCE_RENDER_SAMPLES`、`HCCE_MAT_LIMIT`。

注意：考核最终网络是「检测 8 角点 heatmap」（参考 BoxDreamer），**合成数据的位姿/框标注**可先用 HCCEPose 渲染管线产出，再转成角点标签。

---

## 4. 2026-07-28 端到端受控实验

为判断当前临时 mesh 是否足以继续接流程，已经完成两个隔离实验：

| 数据集 | 数量 | 用途 |
|--------|------|------|
| `data/02_synthetic/pilot_action4/` | 24 张 | 首次端到端冒烟 |
| `data/02_synthetic/pilot_action4_120/` | 120 张 | 增量数据诊断 |

120 张实验已逐项核对：RGB、depth、可见 mask、`scene_gt`、`scene_camera`
均为 120 条。随后完成：

```text
BOP RGB + K/R/t + 固定3D八角点
  -> 90/30 分组训练验证裁剪
  -> 8通道 heatmap 网络
  -> 八角点提取
  -> crop-aware PnP
```

几何链路检查（用真值角点做 PnP）：

```text
平均旋转误差       0.0154°
平均平移误差       0.000026 mm
平均重投影误差     0.0000019 px
```

这证明模型尺度、坐标轴、K/R/t、角点投影、裁剪内参和 PnP 已正确衔接。

网络诊断结果（90 张训练 / 30 张验证，40 epochs）：

```text
最佳角点平均误差   81.88 px / 256 px crop
PCK@0.1            20.83%
PnP平均旋转误差    107.66°
```

该权重不合格。预测图显示角点能分散到物体轮廓附近，但前后、上下及角点编号
大量混淆。当前单图生成 mesh 的轮廓可用于代码联调，表面却没有稳定还原真实
Action 4 的镜头、双屏、按键、Logo 和黑色材质；继续单纯堆这类渲染图不能
替代最终重建。

详细产物：

- `data/03_network/pilot_action4_120_corners/`
- `data/04_train/pilot_corner_heatmap_120/`
- `data/05_test/pilot_pnp_metrics_120.json`

---

## 5. 与考核五步的对应

| 步骤 | 状态 |
|------|------|
| 1. 图片 → 3D 模型 | ⚠️ 临时模型可联调，最终模型仍需补拍/重建 |
| 2. HCCEPose Blender 渲训练数据 | ✅ 24 张与 120 张两级 pilot 均通过 |
| 3. 实现角点 heatmap 网络 | ✅ 轻量 ResNet-style 8 heatmap baseline 已实现 |
| 4. 训练 | ✅ 冒烟训练跑通；当前效果不合格，不能作为最终结果 |
| 5. 目标视频测试 | ⚠️ PnP合成链路已验证，真实视频推理等待合格模型与检测/crop |

---

## 6. 相关路径速查

| 用途 | 路径 |
|------|------|
| HCCEPose 代码 | `开源代码/HCCEPose/` |
| 当前 3D 模型 | `data/01_mesh/current/models/obj_000001.ply` |
| 当前渲染验证 | `data/02_synthetic/pilot_structured_action4_v2/` |
| 历史 TripoSR 源 | `data/01_mesh/selected/mesh.obj` |
| BOP 数据集（本步产出） | `data/02_synthetic/bop_action4/` |
| 120 张受控数据 | `data/02_synthetic/pilot_action4_120/` |
| 八角点训练代码 | `scripts/03_network/train_corner_heatmap.py` |
| PnP验证代码 | `scripts/05_test/evaluate_pnp.py` |
| 仓库文件说明 | `md记录文档/HCCEPose项目文件说明.md` |
| Step1 记录 | `md记录文档/第一步3D模型生成.md` |
| 官方 README | `开源代码/HCCEPose/README_CN.md` |
