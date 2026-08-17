# 0812 YOLO Action4 冒烟阶段

本阶段先验证单类别二维框检测的 synthetic-to-real 可行性；最终研究目标仍是 8 角点 heatmap 与 PnP 位姿估计，YOLO 框检测不能替代该任务。

目录：

- `00_config/`：固定实验参数；
- `01_data_generation/`：Blender 渲染、域变体、标签审计；
- `02_training/`：YOLO11n 训练入口；
- `03_inference/`：真实视频推理与无标注时序统计；
- `04_analysis/`：基线/改进版比较；
- `05_dataset_smoke/`：小规模合成训练/验证数据；
- `05_dataset_smoke_round2/`：宽姿态与无目标困难负样本；
- `05_dataset_smoke_combined/`：第二轮合并数据集；
- `result/`：模型权重、训练图表、真实视频、抽帧和分析报告。

真实视频没有人工框，因此 `frames_eq_2_fraction` 等仅是诊断代理，不是 mAP/precision/recall。训练集和测试视频之间无像素复用。

早期 smoke 结论保留在历史编号目录中。当前最佳链路为 `Best/` 内的 V13 检测器 + V15 复核器 + V16 姿态裁剪桥；V16 只改善下游裁剪完整性与时序稳定性，不改变冻结真实检测门禁。

2026-08-16 的 `13_0816_v44_detector_control/` 以 V13 replay + V44 改良渲染续训 V47，合成 mAP50-95 提升到 0.838，但固定真实稀疏 GT 上从 V13 的 5/8 TP 降为 0/8 TP，判定 FAIL，不更新 `Best/`。

下一阶段已进入 `../02_corner_pose/`：复刻 HCCEPose/BOP 协议生成固定编号 8 角点数据，并验证 heatmap + objectness 训练闭环。

复现环境：Blender 4.2.8 LTS；Conda环境 `mvpainter`；PyTorch 2.11.0+cu128；Ultralytics 8.4.115。实际训练绑定物理GPU 3。
