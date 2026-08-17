# 0812 当前整体 Best Pipeline 审计与训练数据边界

> 审计日期：2026-08-17  
> 审计范围：`00_model_prepare`、`01_YOLO_train`、`02_corner_pose`、`03_real_video_eval`  
> 目的：确认当前各阶段的 Best 归属、说明实际采用的完整链路，并核实真实数据是否进入训练。

## 1. 先给结论

### 1.1 当前主线的三个算法阶段都有自己的 Best

当前被正式保留为主线的阶段快照是：

| 阶段 | 当前 Best | 当前采用版本 | 作用 |
|---|---|---|---|
| YOLO 检测与姿态裁剪 | [`01_YOLO_train/Best`](01_YOLO_train/Best) | V13 + V15 + V16 | 找到左右腕上的 Action4 候选，并生成供角点网络使用的稳定方形 crop |
| 8 角点观测 | [`02_corner_pose/Best`](02_corner_pose/Best) | V51 | 对当前帧和过去两帧进行因果短时序观察，输出 8 个固定编号的二维 heatmap 及辅助置信信息 |
| 真实视频推理与融合 | [`03_real_video_eval/Best`](03_real_video_eval/Best) | V51 + V50 | 将 V51 观测接入 V31/V32/V35 结构链和 V50 有界 Tag 尺度链，输出最终 8 角点连线视频 |

所以，如果问题是“当前主线每个算法阶段是否都有一个明确的最优版本”，答案是：**有，分别位于上述三个阶段自己的 `Best/` 中，没有把三个阶段混放到同一个 Best。**

### 1.2 但 `Best/` 不是完全自包含的一键发布包

这点需要明确区分：`Best/` 是“该阶段当前最优的可查看/可复核快照”，不是把所有历史数据、源场景和上游依赖重新复制一遍的独立安装包。

- `01_YOLO_train/Best` 保存了 V13 权重、V15 权重、V16 规则、代码、训练曲线和真实视频评测结果，但部分数据集 YAML/manifest 仍记录了历史实验目录或 `/tmp` 生成目录。
- `02_corner_pose/Best` 保存了 V51 权重、训练代码、审计摘要、V18 replay 和真实视频对照，但完整的 V51 10,000 样本母集仍在 `02_corner_pose/83_dataset_v51_scaled_temporal_source_1000/`，并未全部复制进 Best。
- `03_real_video_eval/Best` 保存了当前推理/后处理代码、配置、2853 帧结果和对照视频；运行时明确引用 `01_YOLO_train/Best` 的 V16 crop，以及 `02_corner_pose/Best` 的 V51 权重，不能脱离这两个上游 Best 单独运行。
- `00_model_prepare` 是冻结的几何、材质、屏幕和安装上下文资产阶段，没有单独命名为 `Best` 的神经网络快照；它的权威资产是该目录内的 Action4 模型、8 角点合同和上下文场景。

因此：**当前“最优结论”在对应 Best 目录中；当前“完整可重建依赖”仍是整个 0812 阶段目录及其外部引用的组合。**

### 1.3 真实数据没有用于本项目神经网络训练

按当前 Best 的配置、manifest 审计和训练说明，结论为：

> **没有把真实视频像素、真实视频中的人工 2D 框/8 角点、真实伪标签或真实 crop 加入 YOLO/V15/V51 的训练或微调。**

真实视频的用途是：

1. 冻结推理门禁和阶段对比；
2. 检查漏检、误检、crop 覆盖、连续性和视觉观感；
3. 运行最终 `REAL_EVAL_ONLY` 评测；
4. 为是否晋级到 `Best/` 提供验收证据。

这不等于“完全没有使用任何外部预训练”：V13 继承了公开 `yolo11s.pt` 权重；这是通用公开预训练，不是本项目的真实视频训练数据。项目自己的训练像素和标签仍是合成数据。

同时，真实评测指标目前主要是稀疏真值和无标签时序代理，不能把它们表述为已经完成密集真实 8 角点精度验证。

## 2. 整体当前主线

```text
00_model_prepare 冻结 Action4 几何/材质/屏幕/安装上下文/0–7 角点合同
        │
        ├── 合成 RGB + 框标签 ──> 01 Best：V13 YOLO 候选
        │                              │
        │                              ├─ 腕带几何与时序连续性选择
        │                              ├─ V15 合成 crop 复核 rescue gate
        │                              └─ V16 合并候选、EMA、方形 pose crop
        │
        └── 合成 RGB + 8 角点投影/可见性标签 ──> 02 Best：V51 角点观察器
                                               │
真实视频 ──> V16 pose crop ───────────────────┘
                                               │
                                               ├─ 当前帧 + t-1 + t-2（因果、无未来帧）
                                               ├─ 8 个固定 ID heatmap peak
                                               ├─ visibility / concentration / presence
                                               └─ completion 辅助坐标
                                                        │
                                                        v
                         03 Best：V31/V32/V35 结构融合 + V50 Tag 有界尺度
                                                        │
                                                        v
                              8 个二维角点 + 长方体边连接 + YOLO/crop 可视化
```

工程约束保持不变：输出是固定编号的 8 个二维点并连接，不使用相机标定或 PnP 来替代角点观察。

## 3. `00_model_prepare`：几何与渲染资产基准

该目录不是训练网络的 Best，而是所有合成标签和结构约束的上游基准。

权威入口：

- `00_model_prepare/01_model/`：Action4 模型、亮屏/关屏变体、BOP 网格和 `bbox_corners_mm.json`；
- `00_model_prepare/06_lens_v2/`：镜头材质增强；
- `00_model_prepare/08_context_assets_v2/`：腕带、安装件、遮挡、桌布、牛仔服和房间背景；
- `00_model_prepare/08_context_assets_v2/06_quality_profiles/`：高清母版、视频域匹配和困难域质量档。

固定合同包括：

- Action4 尺寸 `70.5 × 32.8 × 44.2 mm`；
- 固定 0–7 三维角点顺序；
- 亮屏/关屏模型标签同构；
- Action4、底座、腕带和线缆的安装关系；
- 由三维角点投影生成二维坐标和可见性，不根据渲染图人工猜点。

这个阶段的资产可以生成训练图，但“已有少量质量样例图”不代表已经是完整训练集；真正进入训练的是后续各阶段生成并审计通过的合成 manifest。

## 4. `01_YOLO_train/Best`：候选检测到 pose crop

入口：[`01_YOLO_train/Best/README.md`](01_YOLO_train/Best/README.md)

### 4.1 V13：高召回 Action4 候选检测器

权重：

`01_YOLO_train/Best/01_detector_v13/result/02_weights/v13_pose_scale_occlusion_best.pt`

方法：

1. 使用 V13 YOLO11s 对整帧生成 Action4 候选框；
2. 合成训练分布覆盖三分之四视角、多面角、近纯侧面、重遮挡、边缘截断和远近尺度；
3. 使用腕带 ROI、候选几何和相邻帧 IoU 连续性选择每只手的候选；
4. 红色框保留为 YOLO 检测框，不能把下游 crop 框重新解释成紧目标检测框。

Best 中的 V13 合成审计为 180 个场景、255 个目标、28 个负场景；V13 文档明确写明训练不使用真实视频像素。固定稀疏真实 GT 上的结果为 TP/FP/FN=`5/3/3`，F1=`0.625`；2853 帧全视频结果属于覆盖率/连续性代理，不是密集 Precision/Recall。

### 4.2 V15：合成 crop 候选复核器

权重：

`01_YOLO_train/Best/02_verifier_v15/result/02_weights/v15_crop_verifier_best.pt`

V15 不改 V13 的网络权重，只在同一腕部 ROI 内进行候选二次判断：

- 输入 `128×128` 合成 crop；
- `rescue_gate=0.10`；
- 只有原候选低于阈值且同腕存在合格替代候选时才替换；
- 如果这是该腕唯一候选，不因复核器不确定而删除。

数据审计 `05_dataset_v15_crop_verifier/dataset_audit.json` 给出：训练集 Action4/负 crop=`1608/1597`，验证集=`331/276`，训练验证源图无交叉，`real_path_hits=[]`。因此 V15 仍是合成 crop 训练。

### 4.3 V16：给角点网络的稳定方形 pose crop

入口：

`01_YOLO_train/Best/03_pose_crop_v16/03_inference/build_pose_crops.py`

V16 **不是新的 YOLO 检测器**，而是冻结 V13+V15 候选后的 crop bridge：

- 合并同腕嵌套候选；
- 保留完整机身和必要安装上下文；
- 采用 proposal scale `1.6`；
- 用 `crop_ema_alpha=0.65` 抑制方形 crop 的帧间跳动；
- 输出下游 8 角点网络需要的 pose crop。

当前 Best 证据是稀疏 8/8 实例覆盖，连续 crop IoU 均值约 `0.8545`，IoU≥0.3 比例约 `0.9559`。它改善的是输入完整性与稳定性，不等价于已经证明 Action4 紧框像素级准确。

最终输入记录在：

`01_YOLO_train/Best/03_pose_crop_v16/result/03_real_eval/v16_full_pose_crops/frame_predictions.json`

## 5. `02_corner_pose/Best`：V51 因果短时序 8-heatmap 观察器

入口：[`02_corner_pose/Best/README.md`](02_corner_pose/Best/README.md)

权重：

`02_corner_pose/Best/04_model/v51_corner_observation.pt`

配置：

`02_corner_pose/Best/00_config/v51_observer.json`

### 5.1 输入与输出

输入是 V16 pose crop 的三帧因果窗口：当前帧 `t`、过去一帧 `t-1`、过去两帧 `t-2`。历史 crop 先映射到当前 crop 坐标，避免把 crop 坐标变化直接当成物体运动；不读取未来帧，因此没有离线双向未来信息造成的零延迟假象。

模型以 ResNet18/FPN 单帧 RGB 主干为基础，加入零初始化时序残差，输出：

- 8 个固定编号 `0…7` 的 heatmap；
- 每个角点的 visibility；
- 目标 presence；
- 8 个角点的 completion 辅助坐标。

训练标签来自固定三维角点投影到 crop 后的二维坐标，并带有 `corner_valid`、`visibility`、目标是否存在等字段。推理时先从每个固定 heatmap 解出 peak 和 concentration，再与 visibility/completion 按当前 V19 解码规则融合；它不是“检测到任意 8 个点后再按位置排序”，固定 ID 是训练和输出合同的一部分。

### 5.2 训练组成

V51 的训练链是：

1. V27 单帧观察器作为初始化；
2. 250 段合成连续 clip 进行时序预训练；
3. 完整 900 段合成 clip 进行超低学习率后训练；
4. 后训练采样约 20% V51 时序数据、80% V18 replay，防止遮挡和负样本能力遗忘。

Best 审计：10,000 个样本、2,000 段长度 5 的合成序列，900 段训练 clip、100 段验证 clip，`compliance=SYNTH_ONLY`。V18 replay manifest 的每条记录也显式标记 `SYNTH_ONLY`，包含正样本、衣物背景、安装件-only 和 near-context 负样本。

### 5.3 当前已验证结果

- 合成验证总体 PCK：`0.566125 → 0.579375`；
- 合成遮挡 PCK：`0.122427 → 0.136511`；
- V18 replay PCK：`0.829444 → 0.828472`，负样本 FP 保持 `0.05`；
- 真实前 450 帧相对 V27 原始观察，形变中位数和角点运动代理有所下降。

这些数字证明 V51 在当前合成验证和时序稳定性门禁上通过，但不等于已经有密集真实 8 角点 GT 证明每个点都贴合机身边缘。

### 5.4 当前 Best 的边界

V51 仍是“观测 heatmap + visibility/concentration + completion 辅助头”的实际版本。它不是已经完成的“可见点 heatmap 与隐藏点结构化补全完全独立、补全头显式读取所有可信可见点”的未来架构；后者属于后续改造方向，不能倒写成当前 Best 已经实现。

## 6. `03_real_video_eval/Best`：真实视频最终融合链

入口：[`03_real_video_eval/Best/README.md`](03_real_video_eval/Best/README.md)

配置：

`03_real_video_eval/Best/00_config/v51_full_pipeline.json`

当前完整结果：

- [`02_full_result/v51_2d_corners.mp4`](03_real_video_eval/Best/02_full_result/v51_2d_corners.mp4)
- [`02_full_result/frame_predictions.jsonl`](03_real_video_eval/Best/02_full_result/frame_predictions.jsonl)
- [`02_full_result/metrics/temporal_full.json`](03_real_video_eval/Best/02_full_result/metrics/temporal_full.json)

### 6.1 运行链路

1. 读取 V16 的 pose crop proposal；
2. 用 V51 权重运行当前帧加过去两帧的 8-heatmap 观察；
3. 将 V51 的 `heatmap_peaks_frame`、`corner_visibility`、`corner_concentration` 写入 V31 结构化基线；V31 的 presence 和结构合同保持不变；
4. V32 使用可信固定 ID peak 更新有限投影长方体，低置信角由结构状态补全，并使用 Tag 平面约束方向/相对几何；
5. V35 对中心、对数尺度和归一化投影视形分别进行自适应平滑，快速运动时避免一味低通造成拖尾；
6. V50 对持续可见的 Tag 使用最小连续帧数、进入/退出 ramp、比例范围和单帧最大步长，只贡献有界的标量尺度，不直接用旧框替换当前角点观测；
7. 绘制固定 0–7 角点及长方体边，同时保留红色 YOLO 框和绿色 V16 crop 框，便于区分上游框与最终角点结果。

复现顺序记录在 [`03_real_video_eval/Best/00_config/RUN_COMMANDS.md`](03_real_video_eval/Best/00_config/RUN_COMMANDS.md)。

### 6.2 当前 Best 的完整视频代理结果

V51+V50 相对 V50：

| 指标（越低越好） | V50 | V51 + V50 |
|---|---:|---:|
| 形变 median | 0.044986 | 0.042239 |
| 形变 P95 | 0.175768 | 0.166448 |
| edge median | 0.038208 | 0.035580 |
| edge P95 | 0.182248 | 0.167835 |
| 角点运动 median | 0.005803 | 0.005805 |
| 质心运动 median | 0.004780 | 0.004819 |

这些是 2853 帧上的结构稳定性、边结构变化和运动代理。由于没有密集真实八角 GT，它们不能单独证明绝对空间位置、长方体大小和朝向已经完全正确。

### 6.3 明确没有使用的东西

- 没有相机标定；
- 没有 PnP；
- 没有用固定模板直接替换每帧网络观测；
- 没有把真实视频反向写入训练 manifest 或网络梯度；
- Tag 只作为运行时二维几何/有界尺度证据，不是训练标签来源。

## 7. 真实数据使用审计

| 位置 | 训练数据边界证据 | 真实视频用途 |
|---|---|---|
| `01_YOLO_train/Best/01_detector_v13` | `0813_v13.md`：训练不使用真实视频像素；训练数据是 V13 合成渲染 | 稀疏 GT、全视频覆盖率/连续性和视觉审查 |
| `01_YOLO_train/Best/02_verifier_v15` | `dataset_audit.json`：`real_path_hits=[]`；V15 config：`training_pixels=synthetic-only` | 复核器推理、候选变化审查和门禁 |
| `01_YOLO_train/Best/03_pose_crop_v16` | 不训练，仅对 V13+V15 结果做规则 crop bridge | 生成真实视频的 pose crop |
| `02_corner_pose/Best` | `v51_observer.json`、`audit.json`、`source_summary.json` 均为 `SYNTH_ONLY`；RUN_COMMANDS 明确禁止真实帧/真实伪标签进入 manifest | 运行 V51 观察器并做无标签 A/B/稳定性验收 |
| `03_real_video_eval/Best` | `v51_full_pipeline.json`：`real_video_training=false`、`training_compliance=SYNTH_ONLY`、`evaluation_compliance=REAL_EVAL_ONLY` | 2853 帧推理、Tag/结构/时序代理指标和最终视频 |

“真实评测”与“真实训练”的边界可写成：

```text
合成渲染 RGB + 合成框/角点标签 ──> 训练/微调/回放
真实视频 ──> 推理、门禁、对比、审查、REAL_EVAL_ONLY
真实视频 ──X──> 训练 manifest、伪标签、梯度更新
```

需要保留的严谨表述是：真实视频曾用于选择是否晋级某个候选版本，以及固定运行时规则的验收；这属于评测和工程选型，不属于把真实像素加入模型训练。

## 8. 哪些实验不属于当前 Best

以下实验目录仍可用于追溯，但不能写成当前主线：

- `01_YOLO_train/13_0816_v44_detector_control/`：V44/V47 合成指标上升，但固定真实稀疏 GT 从 V13 的 `5/8` TP 降到 `0/8`，判退；
- `02_corner_pose` 中的 V39、V40c、V53、V54 等候选：合成或局部指标改善，但真实视频整体观感/尺度/方向/稳定性没有超过当前主线，未替换 `02_corner_pose/Best`；
- `03_real_video_eval` 中的 V52/V53/V54、TTA、ensemble 和其他诊断目录：用于因果排查或候选验证，未晋级 `03_real_video_eval/Best`。

维护规则仍然是：**只有在同一真实留出协议下明确优于当前 Best，并完成代码、权重、配置、结果和合规审计后，才能整体替换相应阶段的 Best；不能只替换一个权重文件。**

## 9. 当前“最佳”的准确含义与限制

当前 Best 的“最佳”是阶段内综合考虑以下因素后的工程最优：

- 合成验证指标；
- 固定真实稀疏 GT 门禁；
- 完整真实视频的时序稳定性代理；
- 人工同帧/视频观感；
- 真实视频不进入训练的合规要求；
- 不使用 PnP/相机标定替代老师要求的 8 个二维角点连接。

它不应被解释为：

- 每一帧都找到了 8 个真实可见角点；
- 每个 heatmap 峰值都已通过密集真实 GT 证明；
- 最终长方体的绝对大小、朝向和边缘位置已经像素级验收；
- `Best/` 目录已经包含所有源数据和外部依赖。

## 10. 后续维护建议

如果后续需要“拷贝到一个目录后即可完全离线复现”的交付包，建议另建一个明确命名的 `delivery_bundle/`，把：

1. 三个阶段 Best 的权重和代码；
2. V16 pose crop manifest；
3. V51 训练/验证 manifest 及必要合成 crop；
4. `00_model_prepare` 中的冻结模型/8 角点合同；
5. 所有配置、运行命令、SHA-256 和依赖路径重写结果；

统一复制并做一次从空工作目录开始的复现测试。当前用户要求的“阶段 Best 归属和方法链路”已经由本文记录，暂不把大体积母集重复复制，以免混淆阶段 Best 和独立发布包。
