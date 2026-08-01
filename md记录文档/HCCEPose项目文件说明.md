# HCCEPose 项目文件说明

> 仓库路径：`预推免/浙大/软院/开源代码/HCCEPose`  
> 论文：https://arxiv.org/abs/2510.10177  
> 整理日期：2026-07-27  
> 用途：读代码 / 临摹渲染流程时对照；考核中主要用到 **Stage 2 渲染相关脚本**，不必整仓当最终系统复现。

---

## 1. 项目在干什么（一句话）

**HccePose(BF)** 是一套 **实例级 6D 物体位姿估计** 流水线：用 BlenderProc 渲合成数据 → 训 YOLO 检测 + HccePose 网络（学正/背面 3D 坐标）→ 用 PnP 求解位姿；可选 FoundationPose / MegaPose 做 RGB-D 微调。

脚本命名 `sX_pY_*.py` 表示流水线阶段：

| 阶段 | 含义 |
|------|------|
| **s1** | 物体模型预处理（中心化、对称、models_info） |
| **s2** | 用 BlenderProc **渲染 PBR 合成训练数据**（考核重点） |
| **s3** | 从渲染数据准备并训练 **YOLO 检测器** |
| **s4** | 生成正背面标签、**训练/测试 HccePose**、各种推理 demo |

---

## 2. 为什么有两个 zip？要不要解压？

根目录里这两个压缩包**不是可有可无的附件**，而是被 README 明确要求解压后使用的第三方工具包副本：

| 文件 | 解压后目录 | 作用 | 你什么时候需要 |
|------|------------|------|----------------|
| **`bop_toolkit.zip`** | `bop_toolkit/` | [BOP Challenge](https://bop.felk.cvut.cz/) 官方工具包：读写 BOP 格式数据、相机/位姿标注、评测等。`HccePose.bop_loader` 会 `import bop_toolkit`。 | **几乎总是需要**。跑推理 demo、训练、读 BOP 数据前都要先解压。 |
| **`blenderproc.zip`** | （按仓库约定解压使用） | 作者改过的 [BlenderProc](https://github.com/DLR-RM/BlenderProc) 相关代码，用于 **s2 合成数据渲染**。 | **做第 2 步渲染时需要**。若只跑现成权重的最小推理 demo，README 写明可暂时不装 `bpy` / blenderproc。 |

官方要求（README）：

```bash
cd HCCEPose
unzip bop_toolkit.zip
unzip blenderproc.zip
```

⚠️ 路径请用**绝对路径**（README 反复强调）。

**为什么以 zip 形式放仓库里？**  
避免你再去找对应版本的 BOP / BlenderProc；作者对 BlenderProc 做了适配新数据集的微调，直接用仓库里这份更稳。

**当前状态提醒：**  
你本机若还没解压，根目录只会看到两个 `.zip`，**不会**出现 `bop_toolkit/` 文件夹——这是正常的，装 Ubuntu 后记得解压。

---

## 3. 根目录文件一览

### 3.1 文档与许可

| 文件 | 作用 |
|------|------|
| `README.md` | 英文完整说明（环境、训练、推理、RGB-D、加速等） |
| `README_CN.md` | 中文版，内容与英文 README 对应，建议优先读这个 |
| `LICENSE` | 开源许可证 |
| `requirements-inference.txt` | **仅推理**用的 pip 依赖清单（不含 `bpy`）。需先按 README 装好带 CUDA 的 PyTorch，再 `pip install -r ...` |

### 3.2 两个工具包 zip（见第 2 节）

| 文件 | 作用 |
|------|------|
| `bop_toolkit.zip` | BOP 工具包压缩包 → 解压为 `bop_toolkit/` |
| `blenderproc.zip` | 改造版 BlenderProc 相关代码 → 渲染合成数据用 |

### 3.3 Stage 1 — 物体模型预处理

| 文件 | 作用 |
|------|------|
| `s1_p1_obj_rename_center.py` | 读入 PLY，把模型中心移到坐标原点，并按 BOP 规范重命名为 `obj_00000X.ply`（需设 `obj_id`） |
| `s1_p2_obj_symmetry.py` | 物体旋转对称分析相关（配合 KASAL 等工具标记对称类型） |
| `s1_p3_obj_infos.py` | 遍历 `models/` 下符合 BOP 规范的 ply（及对称文件），生成标准 `models_info.json` |

考核对应：你用三维生成得到 Action 4 的 mesh 后，若走 HCCEPose 渲染链，通常也要做**中心化 / 命名 / models_info** 这类预处理。

### 3.4 Stage 2 — 渲染合成数据（考核最相关）

| 文件 | 作用 |
|------|------|
| `s2_p0_download_cc0textures.py` | 下载 CC0Textures 材质库（也可用官方提供的轻量 `cc0textures-512`，约 600MB） |
| `s2_p1_gen_pbr_data.py` | **核心渲染脚本**：基于 BlenderProc 生成 PBR 合成图 + BOP 风格标注 |
| `s2_p1_gen_pbr_data.sh` | Shell 循环调用上面的 py。原因：直接长时间 `python` 渲会**内存泄漏**；按 scene 反复起进程可缓解 |

示例调用形态（路径换成你的绝对路径）：

```bash
chmod +x s2_p1_gen_pbr_data.sh
./s2_p1_gen_pbr_data.sh <GPU_ID> <SCENE_NUM> <cc0textures路径> <数据集路径> <s2_p1_gen_pbr_data.py绝对路径>
```

渲染结果大致会出现在数据集目录下的 `train_pbr/`（多 scene、每 scene 多帧 RGB + 位姿等标注）。

### 3.5 Stage 3 — YOLO 检测器

| 文件 | 作用 |
|------|------|
| `s3_p1_prepare_yolo_label.py` | 把 BOP 格式 PBR 数据转成 YOLO 训练标签，生成 `yolo11/` 目录 |
| `s3_p2_train_yolo.py` | 训练 YOLOv11 检测器，产出如 `yolo11-detection-obj_s.pt` |

HccePose 推理时通常先 YOLO 检出物体框，再裁剪送入位姿网络。

### 3.6 Stage 4 — 标签 / 训练 / 测试 / Demo

| 文件 | 作用 |
|------|------|
| `s4_p1_gen_bf_labels.py` | 为合成数据生成 **正表面 / 背表面** 3D 坐标标签图（`train_pbr_xyz_GT_front` / `_back`）。BF = Back & Front。 |
| `s4_p2_train_bf_pbr.py` | **训练 HccePose(BF) 网络**（支持单卡 / 多卡 DDP）；权重写到数据集下 `HccePose/obj_XX/` |
| `s4_p2_test_bf_pbr.py` | 在自建 PBR 数据上测试训练好的模型 |
| `s4_p2_test_bf_pbr_bop_challenge.py` | 在 BOP 七个核心数据集上评测 |
| `s4_p3_test_mi10_bin_picking.py` | **最小推理 demo（推荐先摸）**：单目 RGB，对 `test_imgs/` 跑检测+位姿 |
| `s4_p3_test_mi10_bin_picking_video.py` | 同上，但处理 `test_videos/` 整段视频（更慢） |
| `s4_p3_test_mi10_bin_picking_onnx.py` | 推理后端改为 ONNX |
| `s4_p3_test_mi10_bin_picking_tensorrt.py` | 推理后端改为 TensorRT（依赖更挑环境） |
| `s4_p3_test_mi10_bin_picking_RGBD_foundationpose.py` | RGB-D + FoundationPose 微调 |
| `s4_p3_test_mi10_bin_picking_RGBD_megapose.py` | RGB-D / RGB + MegaPose 微调 |
| `s4_p3_test_mi10_bin_picking_RGBD_FP_vs_MP.py` | 同一帧上对比 HccePose / FoundationPose / MegaPose |
| `s4_p3_test_mi10_tex_objs.py` | 纹理物体 demo（图像） |
| `s4_p3_test_mi10_tex_objs_video.py` | 纹理物体 demo（视频） |

> `mi10` 等是作者示例配置命名；跑之前要按 README 改成你机器上的**绝对路径**，并准备好 HF 上的 `demo-bin-picking/`、`test_imgs/` 等资源。

---

## 4. 核心包 `HccePose/`（Python 模块）

| 文件 | 作用 |
|------|------|
| `network_model.py` | **网络定义**（主干/分割头等，部分改编自 ZebraPose）；含 `HccePose_BF_Net`、权重加载 |
| `tester.py` | **主推理入口**：YOLO 检测 → 裁剪 → 网络前向 → PnP → 结果打包；可挂 FoundationPose/MegaPose 作为可选后处理 |
| `bop_loader.py` | 加载 BOP 风格数据集、ImageNet BGR 归一化常量等（依赖已解压的 `bop_toolkit`） |
| `PnP_solver.py` | 由 2D–3D 对应求解 6D 位姿（PnP / 组合策略） |
| `metric.py` | 位姿相关评测指标 |
| `visualization.py` | 可视化 RGB / mask / 坐标图等叠加结果 |
| `test_script_utils.py` | 各 `s4_p3_test_*.py` 共用的测试辅助函数 |
| `hccepose_acceleration.py` | HccePose 推理加速：PyTorch / ONNX / TensorRT 后端切换与环境检查 |
| `ensure_rgbd_megapose_demo.py` | 保证 RGB-D / MegaPose demo 所需资源与环境就绪（含首次拉依赖等逻辑） |

---

## 5. 可选包 `Refinement/`（RGB-D 微调，考核非主线）

| 文件 | 作用 |
|------|------|
| `foundationpose.py` | 接入 NVIDIA FoundationPose 做位姿微调 |
| `foundationpose_acceleration.py` | FoundationPose 的 ONNX/TensorRT 等加速 |
| `MegaPose.py` | 接入 MegaPose（常在独立 conda 环境子进程中跑） |
| `refinement_group.py` | 组织/组合微调后端 |
| `refinement_test_utils.py` | 微调测试工具（如深度单位换算、对比可视化） |

权重、许可需按 README 从官方渠道获取，**默认不在本 git 快照里**。

---

## 6. 仓库里「看起来没有」但文档会提到的目录

这些通常要从 [Hugging Face — HccePose](https://huggingface.co/datasets/SEU-WYL/HccePose) 另下，或跑 demo 后生成：

| 目录/资源 | 说明 |
|-----------|------|
| `demo-bin-picking/`、`demo-tex-objs/` | 示例数据集 + 预训练权重 |
| `test_imgs/`、`test_videos/`、`test_imgs_RGBD/` | 官方测试图/视频/RGB-D |
| `show_vis/` | README 配图、可视化 gif（克隆时可能未拉全） |
| `cc0textures` / `cc0textures-512` | 渲染用材质库 |
| `train_pbr*`、`yolo11/`、`HccePose/obj_*` | 渲染与训练后在**你的数据集目录**下生成 |
| `scripts/download_hf_assets.py` 等 | 部分脚本在完整上游仓库；你当前快照若没有，可对照 README 用网页/wget 下资源 |

---

## 7. 和浙大软院考核流程怎么对齐

老师五步里，HCCEPose 主要落在 **第 2 步**：

1. 三维生成 → Action 4 的 3D 模型（本仓库之外）  
2. **用本仓库 `s2_*` + `blenderproc.zip` 渲训练数据** ← 重点临摹  
3. 自己实现 8 角点网络（参考 BoxDreamer，不是照搬 `network_model.py` 的 BF 坐标编码）  
4. 在渲染数据上训练你的网络  
5. 在 `head_left_rgb_raw` 上测试  

建议投入优先级：

1. 读 `README_CN.md` 流程章节 + 解压两个 zip  
2. 搞懂 `s1` → `s2`（模型进渲染）  
3. 可选跑 `s4_p3_test_mi10_bin_picking.py` 建立「位姿可视化长什么样」的直觉  
4. `s3`/`s4` 训练与 `Refinement` 先当扩展阅读，除非你要完整复现 HccePose 论文系统  

---

## 8. 快速记忆图

```
物体 mesh (ply)
    │  s1_p1 / s1_p2 / s1_p3
    ▼
models/ + models_info.json
    │  s2_p0 材质 + s2_p1(+.sh) BlenderProc   ← 依赖 blenderproc.zip
    ▼
train_pbr/ 合成图与位姿标注
    │  s3_p1 → s3_p2
    ▼
YOLO 检测权重
    │  s4_p1 正背面 xyz 标签 → s4_p2_train
    ▼
HccePose 权重
    │  s4_p3_* / HccePose/tester.py           ← 常依赖 bop_toolkit.zip
    ▼
图像/视频上的 6D 位姿可视化
```

---

## 9. 参考链接

- 代码：https://github.com/WangYuLin-SEU/HCCEPose  
- 论文：https://arxiv.org/abs/2510.10177  
- 数据与权重：https://huggingface.co/datasets/SEU-WYL/HccePose  
- BlenderProc：https://github.com/DLR-RM/BlenderProc  
- BOP：https://bop.felk.cvut.cz/  
