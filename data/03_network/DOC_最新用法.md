# 网络数据最新用法（0731）

当前无泄漏BB8-v3数据构建：

```bash
python scripts/03_network/build_bb8_v3_target_mix.py --force
```

输出：

```text
data/03_network/bb8_v3_target_mix_pad120/manifest.jsonl
data/03_network/bb8_v3_target_mix_pad120/manifest_finalfit.jsonl
data/03_network/bb8_v3_target_mix_pad120/audit.json
```

普通实验必须用 `manifest.jsonl`；`manifest_finalfit.jsonl` 只有在配方完全冻结后
才能使用。两者都保留 `real_final`，训练器会明确排除。

旧版角点真域微调（历史）：

```bash
python scripts/03_network/train_corner_heatmap_v2.py \
  --manifest data/03_network/real_corner_mix_v1/manifest.jsonl \
  --output data/04_train/corner_heatmap_v2_resnet_b3b_geo \
  --init-ckpt data/04_train/corner_heatmap_v2_resnet_v5mix/best.pt \
  --strong-aug
```

检测数据配置：`data/03_network/yolo_action4_b1c_mix/data.yaml`
