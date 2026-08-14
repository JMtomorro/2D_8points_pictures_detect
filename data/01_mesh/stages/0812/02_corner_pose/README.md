# 02_corner_pose：HCCEPose 风格 8 角点主线

状态：**V18 已扩展到 6000 crop 并加入 10% hard negatives；总体 fixed-ID 门禁仍未通过。**

## V18 扩展结果

- `06_dataset_v18_source_480/`：480 个独立源帧，693 个实例；
- `07_dataset_v18_6000/`：6000 crop，5400 正 + 600 hard negatives；
- 负样本约均分为 mount-only、near-context、garment/background；
- train/val 为 5000/1000，源帧无交集；
- `08_result_v18_fixed_id_6000/`：60 epoch 最佳权重和诊断结果；
- fixed-ID PCK 从 V17 的 0.25 提升到 0.8281；concentration 0.9639、负样本 FP 0.05；
- 可见角点 PCK 0.9036，被遮挡角点 PCK 0.6697，后者是当前主瓶颈。

V18 数据门禁通过，但总体 PCK<0.90，因此权重不进入 Best。详见 `08_result_v18_fixed_id_6000/REPORT.md`。

## 本轮完成

1. 复用当前 V13 刚性双腕场景，按 BOP 约定写出 RGB、相机内参 `K`、物体位姿 `R/t` 和固定编号 0–7 的 8 个三维/二维角点；
2. 使用当前 canonical `obj_000001.ply` 与 `bbox_corners_mm.json`，没有重新定义几何；
3. 生成 24 帧、33 实例、264 角点的 smoke 数据；4 帧为空场景负样本；
4. 生成 125 个 256×256 proposal-scale crop（89 正、36 负），按原始帧切分 train/val；
5. 实现 `ResNet18-FPN + 8 heatmaps + 8 visibility + objectness`，生产选模坚持固定角点 ID，不以对称重标 PCK 替代；
6. 完成 20 epoch CPU 收敛冒烟和验证可视化。

## 可审计结果

- BOP 重投影最大误差：`0.000107 px`；
- PnP 重投影最大误差：`0.000043 px`；
- 几何 SHA256 与 `00_model_prepare/01_model` 一致；
- 20-epoch smoke：固定 ID PCK@0.05=`0.25`，concentration median=`0.0489`；
- objectness 正/负均值：`0.9908 / 0.0788`；
- 正式门禁：**FAIL**（要求 fixed-ID PCK≥0.90 且 concentration≥0.80）。

这说明坐标系、标注、裁剪、反向传播、保存和验证链路均可运行，但 24 帧不足以训练可用角点模型。`05_result/v17_corner_heatmap_smoke/best.pt` 只能用于代码复现，禁止替代当前 Best 或直接接真实 PnP。

## 关键文件

- 协议调研：`00_reference/HCCEPose_BOP_SURVEY.md`
- 历史真实域失败证据：`00_reference/LEGACY_G3_REAL_FAILURE.md`
- 渲染：`01_data_generation/render_corner_bop_smoke.py`
- 几何审计：`01_data_generation/audit_corner_bop.py`
- 裁剪：`01_data_generation/prepare_corner_crops.py`
- 数据与 GT 可视化：`02_dataset_smoke/audit/`
- 训练：`03_training/train_corner_heatmap.py`
- 预测可视化：`04_inference/visualize_corner_predictions.py`
- smoke 结果：`05_result/v17_corner_heatmap_smoke/`

## 下一门槛

保持 V18 的 6000-crop 数据、split 和门禁冻结；下一轮只针对遮挡角点增加分层采样和结构化 amodal 补全。达到 synthetic fixed-ID 总体 PCK≥0.90 后，再在冻结真实视频上只做推理评估。历史 Oracle 结果已经证明，仅复用旧 G3 权重或继续收紧 YOLO 框不能解决真实域角点失败。
