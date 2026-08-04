# S10 Pack B — 冲超 H1 的真序列标注

最终目标：在 **不加拖尾 EMA 门控** 的前提下，用可学习时序超过 H1（全片 cross≤2.20、跟手可接受）。

## 路径（已锁定）

```text
G1_vis（已有） 
  → Pack B 真近邻序列（本步）
  → 重训 + 闭环 scheduled sampling
  → G2 逐角 K（学出来的信任，不是 EMA）
  → 过闸才碰全片 / 换交付
```

## 先标 B1 优先集（去重后）

只含 **button_A / button_B / clear_control**（最影响超 H1 的难段 + 跟手对照）：

```bash
source scripts/activate_hccepose.sh
python scripts/05_test/label_amodal_crops.py \
  --crops data/05_test/labels/s10_true_sequence/crops \
  --list  data/05_test/labels/s10_true_sequence/todo_B1_priority.txt \
  --meta  data/05_test/labels/s10_true_sequence/meta_B1_priority.json \
  --output data/05_test/labels/s10_true_sequence/amodal_s10_B1_labels.json \
  --cheat-sheet data/05_test/result/picture/VIEW_BB8_real_id_panel.jpg
```

键位提醒：点满 8 个 amodal 角 → `v` 不可见 → `i` 不确定 → `n` 下一张。  
**同一段 sequence 不要拆进 train/val**（打包时我会按整段切）。

可分批：先把 list 里 `button_A` 做完就能先训一刀；不必一次做完。

## 标完我会做什么

1. 合并进数据集，按整段划分 train/val  
2. 只用 gap≤5 真 prior 重训（接 G1_vis）  
3. button_A / clear_control **raw** 对照（禁止 nolabel_gate）  
4. 够线再开 G2；否则继续补 B  

## 超 H1 的硬条件（提醒）

- raw 或「所学门控」下 full cross ≤ 2.20  
- lag 可接受（不能再靠 EMA 换分）  
- same-ID 不退化  
