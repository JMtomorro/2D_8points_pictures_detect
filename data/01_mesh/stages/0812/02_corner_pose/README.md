# 02_corner_pose：HCCEPose 风格 8 角点主线

状态：**V51 因果对齐三帧 8-heatmap 观察器已替换 V27，成为本阶段当前 Best。** 它只使用当前帧和过去两帧，先将历史图像映射到当前 V16 crop 坐标，再做短时序残差观察；训练保持 `SYNTH_ONLY`，并已通过 V18 防遗忘与完整真实视频无标签 A/B。最终稳定融合仍单独保存在 `03_real_video_eval/Best`。

## V51 当前 Best：因果短时序 8-heatmap

- 新增 1000 段、10,000 实例的纯合成连续序列，覆盖左右安装面、屏幕/侧面、四档 V16 proposal 尺度、交叉手遮挡和快速运动；
- 40/250/900 段等预算规模曲线确认独立数据增加有效，但 900 段在相同步数下已出现收益平台；
- 最终采用 V27 单帧预训练、250 段时序预训练、完整 900 段超低学习率后训练，并混入 80% V18 replay；
- 固定 V51 验证集总体/遮挡 PCK 为 `0.579375 / 0.136511`，V18 replay 保持 `0.828472`；
- 真实前 450 帧相对 V27 原始观察，形变中位数 `0.54486 -> 0.50844`，角点运动 `0.02161 -> 0.02030`；
- 权重、H.264 原始观察视频、数据审计、代码和测试均在 `Best/`，详见 `Best/README.md`。

## V41 母版刚性安装、亮屏与紧 Crop：数据 PASS，待训练

- 删除旧渲染器对 Action4 单独施加的 78 mm 横移、90° 旋转和第二套简化支架；
- 相机、母版导轨、转轴、接触底座只通过同一 wrist root 整体变换；
- 删除虚假中央对焦框和右侧绿线，只保留亮屏及左上约四分之一宽度的程序二维码；
- 正式数据为 `57_dataset_v41_rigid_bright_tight_source_100/` 和 `58_dataset_v41_rigid_bright_tight_8000/`；
- 8000 crop 的目标占比为 0.72/0.78/0.84/0.88，所有正样本保留完整 8 角，完整报告见 `54_result_v41_rigid_bright_tight/REPORT.md`。

## V40 高质量合成数据与 V40c 保守适配：数据 PASS，模型判退

- 虚假肉色椭球和穿越机身的程序化支架均归零；仅保留真实 3D 上下文几何；
- 源图由 640×488 提到 1280×976，有效目标最小尺寸 90.3 px，crop 清晰度代理提高约 2.27 倍；
- 实际 V16 输入目标占比中位数为 0.501，因此最终数据使用 0.42/0.50/0.58/0.64，而不是过紧的 0.60--0.82；
- V40c 相对 V39 明显改善真实稳定性，但相对 V27 的 fused 形变/角点运动中位数仍由 0.5449/0.02161 退化为 0.5840/0.02337；
- 当前最优质的新训练 crop 是 `51_dataset_v40b_matched_scale_8000/`，可视审计为 `51_dataset_v40b_matched_scale_8000/audit/positive_contact_sheet.jpg`；
- 完整结论见 `50_result_v40_real_crop/REPORT.md`、`52_result_v40b_matched_scale/REPORT.md` 和 `53_result_v40c_conservative_adapt/REPORT.md`。

## V39 合同域全解冻重训：合成通过、真实判退

- 冻结 `action4_v26_v37_fixed_id_v39`：显式分离历史 Y 反射与左右手 proper installation rotation，禁止隐式 mesh anchor；
- 新增 320 张 V26 合同源图和 8000 crop，最终 train 为 V18/V26/V37=`5000/7000/2000`，原冻结 val 保持 `1000/750/400`；
- 解冻 ResNet18 RGB 主干、FPN、8 个固定 ID heatmap 及辅助头；V18 replay 保留 0.8113 PCK；
- V26+V37 fused/raw heatmap PCK=`0.7922/0.7871`，symmetry relabel=0；但 V26 右手仅 `0.5926`；
- 真实前 450 帧 V39 fused 形变 median=`0.6256`，退于 V27 的 `0.5449`；纯 heatmap 也退化。

完整合同、数据、代码、权重和判退证据保存在 `42_result_v39_contract_single_frame/`，详见其 `REPORT.md`。真实 A/B 在 `../03_real_video_eval/16_result_v39_observation_candidate/`。

## V27 历史 Best

- V26 困难样本仅以 5% replay（250/5000）混入 V18 train，冻结的 1000 条 V18 validation 不变；
- 单帧观测标定后总/可见/遮挡 PCK 为 `0.83264 / 0.90421 / 0.68258`，均高于旧 V19；
- 接入相同 V23 投影先验后为 `0.84639 / 0.90974 / 0.71355`，相对 V24 三项均提高；
- 新模型只负责角点，presence 使用冻结旧 Best 独立守门，避免真实视频中的衣服/支架假 crop 被新增放行；
- 训练保持 `SYNTH_ONLY`；真实视频仅用于无标签固定协议验收。

V27 现作为 V51 的冻结初始化与对照保留；历史完整交付可从 `/tmp/02_corner_pose_Best_v27_backup_20260817` 恢复。

## V33/V34 近景重遮挡扩展：模型候选判退

- V33 新增 240 张独立纯合成源图，其中 91.99% 带额外遮挡，不可见角比例 38.55%，目标宽度中位数 80.24 px；固定 ID、BOP 重投影和数据切分审计均通过。
- V33 以 5% replay 微调后未同时超过 V27 的总/可见/遮挡观测门禁。
- V34 在相同纯合成数据上增加 JPEG 压缩与方向运动模糊，校准观测达到 `0.83389 / 0.90441 / 0.68602`，三项略高于 V27 的单帧观测；但接入同一结构化细化后，没有候选同时超过 V27 的 `0.84639 / 0.90974 / 0.71355`，真实视频抖动尾部也变差。
- 因此 V33/V34 均保留为历史实验，不替换本阶段 `Best`。该轮渲染扩展源图位于 `27_dataset_v33_close_occluded_source_240/`，可视审计为 `27_dataset_v33_close_occluded_source_240/audit/corner_overlay_contact_sheet.jpg`。

## V26 纯合成针对性重渲染：模型候选判退

- 不使用真实数据，增加近景强透视、手/支架重遮挡、程序化 QR/UI、曝光和构图随机化；
- 80 帧源集的不可见角点比例为 `31.64%`，固定 ID/重投影数据门禁通过；
- 联合微调为 `0.8074 / 0.8862 / 0.6422`（总/可见/遮挡 PCK），明显低于 V19；
- 冻结 8-heatmap 主路径、仅微调 completion 并校准后为 `0.8290 / 0.9038 / 0.6723`，仍低于 V19 `0.8313 / 0.9038 / 0.6791`；
- 两个高比例候选均判退；之后的 5% replay V27 通过，过程结果仍保留供审计。

详见 `17_dataset_v26_targeted_source_80/REPORT.md`、
`20_result_v26_targeted_finetune/VERDICT.md` 和
`21_result_v26_completion_replay/VERDICT.md`。

## V24 结构化相机细化结果

- V19 校准融合点提供可见二维观测，V23 提供有限投影相机先验；
- 以 `concentration²` 加权观测，用先验强度 `0.03` 和一次 IRLS 重新求解同一投影相机；
- 冻结验证集总/可见/遮挡 PCK：`0.8432 / 0.9054 / 0.7127`；
- 相对 V19 分别提升 `+0.0119 / +0.0016 / +0.0335`，五个尺度档均为正增益；
- 输出 8 点必定来自同一个投影长方体，固定编号与连边关系不再乱序。

V24 已进入本阶段独立的 `02_corner_pose/Best`，完整结果见 `15_result_v24_prior_refinement/REPORT.md`。

## V19 重遮挡补全结果

- 冻结 V18 的 ResNet18-FPN、8 个 heatmap、visibility 和 objectness 分支，只训练新增的空间全局坐标补全头；
- 训练时按遮挡角点比例重采样，遮挡角点坐标损失为可见角点的 3 倍；
- 生产融合规则固定为：仅当 `visibility<0.30` 且 `heatmap concentration<0.70` 时使用补全坐标；
- 同一冻结验证集上，总 PCK `0.8281 → 0.8313`，可见 PCK `0.9036 → 0.9038`，遮挡 PCK `0.6697 → 0.6791`；
- 总平均误差 `13.64 → 12.30 px`，遮挡平均误差 `22.04 → 18.55 px`；
- 负样本分支完全冻结，FP 保持 `0.05`；
- 168 个预设融合候选中有 12 个通过替换门禁，完整结果保存在 `10_result_v19_occlusion_completion_fixed64/fusion_calibration.json`。

V19 现作为 V24 的二维观测组件保留，不再单独作为当前 Best 输出。

## V18 扩展结果

- `06_dataset_v18_source_480/`：480 个独立源帧，693 个实例；
- `07_dataset_v18_6000/`：6000 crop，5400 正 + 600 hard negatives；
- 负样本约均分为 mount-only、near-context、garment/background；
- train/val 为 5000/1000，源帧无交集；
- `08_result_v18_fixed_id_6000/`：60 epoch 最佳权重和诊断结果；
- fixed-ID PCK 从 V17 的 0.25 提升到 0.8281；concentration 0.9639、负样本 FP 0.05；
- 可见角点 PCK 0.9036，被遮挡角点 PCK 0.6697，后者是当前主瓶颈。

V18 数据门禁通过，但总体 PCK<0.90；目前作为 V19 的冻结基线保留。详见 `08_result_v18_fixed_id_6000/REPORT.md`。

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

V20 仿射头、V21 透视头、V22 相机直接监督与 V23 近景重采样已依次完成。V23 是目前最好的完全投影结构模型，总/可见/遮挡 PCK 为 `0.7971 / 0.8529 / 0.6800`。其遮挡指标已达到 V19，但总体和可见指标未达到，因此 V20–V23 均已判退且未替换 `Best`。详见各结果目录的 `REPORT.md`。

当前 synthetic 总 PCK `0.8464` 仍未达到 0.90。真实视频中的可见面贴合与时序抖动由 `03_real_video_eval` 的 V32 处理，不改变本阶段单帧 V27 Best 的归属。若规则未来允许，仍应建立独立真实 fixed-ID 角点 GT；当前遵守老师要求，不用真实数据训练。
