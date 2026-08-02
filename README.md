# 2D 8-Points Picture Detect

单目 RGB 视频上 **DJI Action 4 实例级 2D 八角点检测** 工程。  
主验收指标：在目标视频上稳定输出 **8 个二维角点**（不依赖 PnP、不依赖相机标定）。

> 浙大软院 · 彭思达老师 · 动手能力考核  
> 背景说明见 [`background.md`](background.md)

---

## 仓库内容（高价值交付）

本仓库**只推送当前主线**所需内容；历史迭代在本地 `**/stages/` 目录，**不纳入 Git**。

| 路径 | 内容 |
|------|------|
| `scripts/` | 全流程脚本（mesh → 合成 → 网络 → 训练 → 测试） |
| `md记录文档/` | 过程记录、规划、合规审计 |
| `data/01_mesh/current/` | 合规程序化 Mesh（B3b 主线） |
| `data/04_train/yolo_action4_b1c_mix/` | **检测权重（B1c）** |
| `data/04_train/corner_heatmap_v3_b8_12a_from11a/` | **角点权重（B8.12a，当前推理主用）** |
| `data/04_train/corner_heatmap_v2_resnet_b3b_geo/` | 角点基线（B3b） |
| `data/04_train/corner_s9_e3_deep/` | S9 时序条件化试验权重（E3 deep） |
| `data/05_test/labels/` | 真实视频人工角点标注 |
| `data/05_test/result/` | 当前交付视频 / 图 / 指标 |
| `data/05_test/config/b9_1_temporal/` | B9.1 推理所需 ref_bank 与 reliability 标定 |
| `Mycode/H1_delivery/` | **H1 交付包**（设计、代码、权重、结果、复现脚本） |
| `data/03_network/real_corner_mix_v1/` | B3b 微调 manifest |
| `data/03_network/bb8_s9_amodal_sequence_v1/` | S9 amodal 序列标注 |
| `论文/` | BoxDreamer / HCCEPose 参考论文 PDF |

进度入口：`md记录文档/process/主线进度总览.md`  
当前结果入口：`data/05_test/result/CURRENT.md`

---

## 第三方依赖（不随仓库推送）

以下代码体积大且本身来自 Git，请在本项目根目录下自行 clone：

```bash
mkdir -p 开源代码
git clone https://github.com/WangYuLin-SEU/HCCEPose.git 开源代码/HCCEPose
git clone https://github.com/zju3dv/BoxDreamer.git       开源代码/BoxDreamer
git clone https://github.com/VAST-AI-Research/TripoSR.git 开源代码/TripoSR
```

TripoSR 预训练权重需按上游 README 下载到 `开源代码/TripoSR/pretrained/`。

HCCEPose 环境配置：

```bash
bash scripts/02_synthetic_data/setup_hccepose_env.sh
source scripts/activate_hccepose.sh   # 需按本机 conda 路径修改脚本内 source 行
```

---

## 环境

- Python 3.10 + PyTorch + OpenCV + Ultralytics（YOLO）
- 推荐 conda 环境名：`hccepose`
- 激活脚本：`scripts/activate_hccepose.sh`（请把其中的 `miniconda3` 路径改成你的本机路径）

---

## 测试视频

目标视频**不在仓库内**（体积与隐私）。请自行放置：

```text
data/00_raw/test_video/head_left_rgb_raw.mp4
```

来源：考核包 `head_left_rgb_raw.mp4.zip`（见 `background.md`）。

---

## 快速复现（当前交付）

### 1. soft-face v1.4（静态后处理交付）

```bash
source scripts/activate_hccepose.sh

python scripts/05_test/run_video_cube_overlay.py \
  --video data/00_raw/test_video/head_left_rgb_raw.mp4 \
  --detector data/04_train/yolo_action4_b1c_mix/weights/best.pt \
  --corner-ckpt data/04_train/corner_heatmap_v3_b8_12a_from11a/best.pt \
  --corner-decoder local_softargmax \
  --crop-padding 1.20 \
  --draw-mode corners --vis-draw-mode all --ema 0 \
  --soft-face --soft-face-version v1.4 --soft-face-e-temporal 0.0 \
  --output data/05_test/result/video/VIEW_B9_B8.12a_softface_all8_ema0_full.mp4 \
  --stride 2 --max-frames 2000 --start-frame 0
```

### 2. B9.1 T3.4 + H1（时序结构 + 检测门控 + 参考形状）

```bash
python scripts/05_test/run_video_cube_overlay.py \
  --video data/00_raw/test_video/head_left_rgb_raw.mp4 \
  --detector data/04_train/yolo_action4_b1c_mix/weights/best.pt \
  --corner-ckpt data/04_train/corner_heatmap_v3_b8_12a_from11a/best.pt \
  --corner-decoder local_softargmax --crop-padding 1.20 \
  --draw-mode corners --vis-draw-mode all --ema 0 \
  --temporal-structure t3.4 \
  --ref-bank data/05_test/config/b9_1_temporal/ref_bank_v1.json \
  --reliability-calib data/05_test/config/b9_1_temporal/reliability_calibration.json \
  --det-evidence-gate --det-evidence-topk 5 \
  --det-evidence-min-peak 0.40 --det-evidence-min-score 0.18 \
  --family-hysteresis h1 \
  --output data/05_test/result/video/VIEW_B9_1_T3.4_H1_full.mp4 \
  --stride 2 --max-frames 1425 --start-frame 0
```

### 3. 现成结果

无需重跑时，直接查看 `data/05_test/result/CURRENT.md` 所列视频与指标。

---

## 主线方案摘要

```text
RGB 视频
  → YOLO 检测 crop（B1c）
  → ResNet 8×heatmap（B8.12a）
  → local_softargmax 解码
  → 可选 soft-face v1.4 或 B9.1 时序后处理（T3.4 + H1）
  → 2D 八角点可视化
```

- **B3b**：合规角点基线权重
- **B8.12a**：当前推理主用角点权重
- **B9.1 H1**：时序结构试验交付（见 `VIEW_B9_1_T3.4_H1_full.mp4`）
- **S9 E3 deep**：时序条件化网络试验（见 `VIEW_S9_E3_deep_full_heatmap.mp4`）

详细过程见 `md记录文档/`；合规说明见 `md记录文档/合规/0731模型数据与许可审计.md`。

---

## 许可与合规

- Ultralytics YOLO：**AGPL-3.0**（闭源分发需注意义务）
- 正式主线 Mesh 为程序化生成，不含 Hunyuan/GLB 资产
- GLB/Hunyuan 相关实验仅作本地研究对照，**不在本仓库**

---

## 目录结构

```text
.
├── background.md          # 考核背景
├── scripts/               # 全流程脚本
├── md记录文档/            # 过程记录与规划
├── data/
│   ├── 01_mesh/current/   # 当前 Mesh
│   ├── 03_network/        # manifest / schema
│   ├── 04_train/          # 当前权重
│   └── 05_test/           # 标注、结果、配置
├── Mycode/H1_delivery/    # H1 交付归档（见 Mycode/README.md）
├── 论文/                  # 参考论文 PDF
└── 开源代码/              # 需自行 clone（见上文）
```
