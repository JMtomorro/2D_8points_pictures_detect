# 06_0813_sim2real_diagnosis

本目录是 2026-08-13 的 Action4 合成数据到真实视频诊断阶段。先读 `0813.md`，再看：

1. `result/06_final_summary/experiment_summary.json`：四个版本的可比指标和结论。
2. `result/04_comparison/`：真实/合成目标裁剪、V4/V5/V6 外观对照。
3. `result/05_training_process_jpg/`：按 V3/V4/V5/V6 分类的训练过程 JPG/PNG。
4. `result/03_real_eval/`：标注视频、逐帧预测、冻结稀疏 GT 指标。
5. `result/02_training/*/weights/best.pt`：各版本权重。

注意：当前没有可宣称为稳定真实识别的模型。V3 在 8 个稀疏真实实例中命中 1 个；V4–V6 为 0 个。V6 将同条件误检从 V5 的 11 个降至 2 个，但召回仍为 0。
