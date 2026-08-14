# 02_corner_pose 当前 Best

阶段归属：**二维固定编号 8 角点 / 遮挡角点补全 / 后续 PnP 输入**。

禁止将本目录与 `01_YOLO_train/Best` 混用：YOLO Best 负责目标检测和 crop，本目录只保存角点与位姿阶段当前最优、可复现的方案。

## 当前版本

- 版本：V18 fixed-ID 6000 crop；
- 状态：当前最好基线，**总体门禁尚未通过**；
- 最佳 epoch：47；
- fixed-ID PCK@0.05：0.8281；
- 可见角点 PCK@0.05：0.9036；
- 遮挡角点 PCK@0.05：0.6697；
- concentration median：0.9639；
- 负样本 FP：0.05。

V19 只有在冻结的同一验证集上同时满足以下条件，才允许替换本目录：总体 PCK 高于 0.8281、遮挡角点 PCK 高于 0.6697、可见角点 PCK 不低于 0.9036，且负样本 FP 不高于 0.05。

## 目录

- `01_data_generation/`：数据生成、裁剪与审计代码；
- `02_dataset_v18_source_480/`：480 个独立源帧及 BOP/几何数据；
- `03_dataset_v18_6000/`：冻结的 6000-crop 训练/验证集；
- `04_training_code/`：进入 Best 时的训练代码快照；
- `05_inference_code/`：进入 Best 时的评测与可视化代码快照；
- `06_result_v18/`：权重、配置、曲线、分层指标与预测图。

关键结论见 `06_result_v18/REPORT.md` 和 `06_result_v18/stratified_metrics.json`。
