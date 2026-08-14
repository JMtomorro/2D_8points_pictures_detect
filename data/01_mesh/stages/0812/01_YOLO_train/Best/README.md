# 当前最优实验：V13 + V15 + V16

更新时间：2026-08-14

这里是当前最佳检测到姿态裁剪方案的完整查看快照。完整链路为：

1. V13 YOLO11s 生成候选框；
2. 固定腕带几何与时序连续性选择候选；
3. V15 合成 crop 复核器只在同腕存在合格替代候选时替换低分候选；
4. V16 合并同腕嵌套候选并生成稳定方形 pose crop，避免把支架局部框直接送入角点网络；
5. 如需回退，可关闭 V16 或 V15，原 V13 路径保持可用。

## 为什么选它

- 冻结稀疏真实 GT（4 帧、8 实例，IoU=0.30）：TP=5、FP=3、FN=3，Precision=Recall=F1=0.625；
- V15 与 V13 的当前最高稀疏 F1 持平，主要修正衣领、胸口布料、袖口和桌布候选；
- V16 修正首帧右腕支架局部框，冻结 8 个 GT 的 pose crop 覆盖为 8/8；
- V16 全视频连续 IoU 均值为 0.8545（V15 为 0.7408）；
- V16 连续 IoU≥0.3 比例为 0.9559（V15 为 0.8772）；
- 检出帧率和双目标帧率保持不变，没有靠放宽检测换取稳定性。

全视频没有密集人工真值，因此覆盖率、双目标帧率和连续 IoU 只是诊断代理，不能解释为正式 Precision/Recall。V16 的框是下游 pose crop，也不能重新解释成 detector tight box。

## 快速查看

- V16 最终姿态裁剪视频：`03_pose_crop_v16/result/03_real_eval/v16_full_pose_crops/annotated.mp4`
- V16 首帧修正：`03_pose_crop_v16/result/03_real_eval/v16_full_pose_crops/frame000.jpg`
- V15 检测复核视频：`02_verifier_v15/result/03_real_eval/v15_full_rescue010/annotated.mp4`
- V15 变化帧图集：`02_verifier_v15/result/03_real_eval/v15_full_rescue010/changed_frames_review.jpg`
- V15 稀疏 GT 可视化：`02_verifier_v15/result/03_real_eval/v15_smoke_rescue010/sparse_gt_metrics_annotated.jpg`
- V13 全视频回退版：`01_detector_v13/result/03_real_eval/v13_full_video_geometry_temporal/annotated.mp4`

## 核心权重与代码

- V13 检测器权重：`01_detector_v13/result/02_weights/v13_pose_scale_occlusion_best.pt`
- V15 复核器权重：`02_verifier_v15/result/02_weights/v15_crop_verifier_best.pt`
- V13 数据生成/训练/推理/分析：`01_detector_v13/01_data_generation/` 至 `04_analysis/`
- V15 数据生成/训练/推理/分析：`02_verifier_v15/01_data_generation/` 至 `04_analysis/`
- V16 固定参数：`03_pose_crop_v16/00_config/v16_config.json`
- V16 姿态裁剪入口：`03_pose_crop_v16/03_inference/build_pose_crops.py`

## 数据边界

V13/V15 训练和微调未使用用户真实视频像素；真实视频只用于推理、冻结门禁和结果审查。V15 复核器为随机初始化；V13 检测器继承公开 `yolo11s.pt` 预训练权重。

## 维护规则

`Best/` 只保存一个当前最优完整快照。角点 V17 smoke 因正式门禁失败，不进入 Best。以后出现经同等或更严格真实评估确认的更优方案时，先构建并校验新快照，再整体替换这里的旧内容；历史实验仍保留在编号目录中。
