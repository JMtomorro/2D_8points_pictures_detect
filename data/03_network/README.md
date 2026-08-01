# data/03_network · 网络输入数据集

> 约定（0730）：外层 = **当前训练/微调仍用的 manifest 与 YOLO 集**；旧版进 `stages/`。

## 外层先看

| 路径 | 说明 |
|------|------|
| `yolo_action4_b1c_mix/` | **检测训练数据（B1c）** |
| `real_corner_mix_v1/` | **真点微调 mix manifest（B3/B3b）** |
| `real_corner_finetune/` | 真图 crop（manifest 内路径指向这里） |
| `train_structured_action4_v4v5_mix_corners/` | A6 / v5mix 角点训练 |
| `train_structured_action4_v5_dual_corners/` | 纯 v5 角点集 |
| `bb8_v3_target_mix_pad120/` | **0731无泄漏BB8-v3数据**：去重、时间切分、pad1.20、valid mask |
| `bb8_v3_current_target_mix_pad120/` | **合规current版**：同一真实切分 + 480/80 current-v5合成，无GLB |
| `DOC_最新用法.md` | 训练入口 |

`bb8_v3_target_mix_pad120/` 包含18条real_adapt、10条real_val、
4条real_final、450条合成train和80条synth_val。`real_final` 不被训练器加载。
由于不可见角仍有人工推测，它是诊断集，不是论文级真实姿态GT。

正式训练/审计优先使用 `bb8_v3_current_target_mix_pad120/`；前一个目录包含
GLB/Hunyuan衍生合成数据，只保留作研究对照。

## 归档 `stages/`

| 目录 | 内容 |
|------|------|
| `STAGE-early_pilots/` | 早期 pilot corners |
| `STAGE-A_corners/` | v1/v3/v4_asym/v4_dual corners |
| `STAGE-B_detect/` | YOLO dual_pilot / B1b |
