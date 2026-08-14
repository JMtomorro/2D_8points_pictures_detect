# V18 fixed-ID 角点训练报告

状态：**6000-crop 数据门禁通过；模型总体 fixed-ID 门禁未通过，不进入 Best。**

## 数据

- 480 个独立源帧：400 train / 80 val；
- 693 个 Action4 实例、5544 个三维投影角点；
- 6000 个 256×256 proposal-matched crop：5000 train / 1000 val；
- 5400 正样本 + 600 hard negatives（10%）；
- hard negatives：mount-only 201、near-context 200、garment/background 199；
- 正样本目标占比五档：0.32、0.40、0.48、0.56、0.64，约 1080/档；
- 固定角点 ID 0–7；源帧 train/val 交集为 0。

源数据 BOP 重投影最大误差 `0.000161 px`，PnP 重投影最大误差 `0.000075 px`，canonical mesh/corner schema 哈希一致。

## 训练

- 网络：ResNet18-FPN + 8 heatmaps + 8 visibility + objectness；
- loss：spatial CE，未启用 sym-loss；
- 60 epoch，最佳第 47 epoch；
- 生产选模使用 fixed-ID PCK，不使用对称重标结果替代。

## 最终验证

| 指标 | 结果 | 门槛 | 判定 |
|---|---:|---:|---|
| fixed-ID PCK@0.05 | 0.8281 | ≥0.90 | FAIL |
| concentration median | 0.9639 | ≥0.80 | PASS |
| negative FP | 0.0500 | ≤0.05 | PASS |
| 可见角点 PCK | 0.9036 | 参考 | PASS |
| 被遮挡角点 PCK | 0.6697 | 参考 | 瓶颈 |

objectness 均值：positive `0.9885`、garment/background `0.0004`、mount-only `0.0816`、near-context `0.0789`。hard negatives 已明显生效。

## 结论

本轮不应继续堆普通清晰样本或调低门槛。无遮挡角点和负样本已经达到目标，主要问题是重遮挡下的 amodal 角点补全。下一轮建议保持 V18 数据与门禁冻结，增加遮挡分层采样和基于可见角点/长方体拓扑的结构化补全；在总体 fixed-ID PCK 达到 0.90 前，不接真实 PnP，不更新 `01_YOLO_train/Best`。

## 产物

- 权重：`best.pt`（仅研究候选）
- 总结：`summary.json`
- 分层指标：`stratified_metrics.json`
- 验证预测：`val_predictions.jpg`
- 曲线：`training_curves.png`
