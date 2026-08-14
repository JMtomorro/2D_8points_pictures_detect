# G5d Oracle 因果实验报告

> 日期：2026-08-08  
> 合规：**REAL_EVAL_ONLY**（见 `DO_NOT_TRAIN.md`）。真实帧/人工紧框/本报告产物 **禁止**进入任何训练 manifest、伪标签或选模。  
> 依据：`md记录文档/process/0808_当前破局深度思考.md` §四 / §八 P0  
> 权重：冻结 `data/04_train/corner_heatmap_g3_v3/best.pt`（只推理）  
> 推理关闭：top-6 强制回退、PnP、hold、EMA

---

## 〇、结论先行

### 一句话

**人工紧框（Oracle）把 Action4 裁到正确尺度后，当前 G3 在真实域上仍几乎组不出 ≥4 个过门角点（60 例中 0 例 n_pass≥6；empty≈52%）。因此「只做更紧检测、不碰 G3」不够；Stage C / G3 v4（存在性 + 固定编号 + 提案匹配尺度）是必需项，局部紧框检测仍要并行，但不能单独救命。**

### 决策矩阵落点

| 观察（本次） | 对应文档分支 | 判定 |
|---|---|---|
| Oracle 在 FULL 可见紧框上 raw 多角点仍差 | 「Oracle FULL 也差 → Sim2Real」 | **命中 → 必须 Stage C / G3 v4** |
| Oracle crop 边长中位 168px ≪ W4.0 的 533px | 尺度错位证据成立 | **命中 → 局部紧框检测仍要做** |
| maxC 常 >0.7 但 n_pass 仍接近 0 | 单峰≠八角；缺关联/存在性 | **命中 → objectness + 取消靠单峰凑数** |
| Y 仅 14 条（槽77审计帧少 YOLO） | 样本不足下结论 | 仅作参考 |

**下一步（有序，不是二选一）**：

1. **Stage C / G2 v4**：提案匹配尺度 + 近腕 hard-neg 正负反事实 + fixed-ID（去生产路径 sym 主门）  
2. **D0 局部紧框检测**：腕带规范 crop 上训 objectness+center+size（与 G3 v4 同分布）  
3. 生产链去掉 top-6；二维主输出，PnP 旁路  

在 Oracle 报告之前禁止再盲调 G5b 阈值 —— **本报告即关门那一刀。**

---

## 一、合规自检

| 项 | 状态 |
|---|---|
| 标签 `compliance=REAL_EVAL_ONLY` | 60/60 |
| `DO_NOT_TRAIN.md` | 已放置于 runtime 根目录 |
| 是否写入 train manifest | **否** |
| 是否更新 G3/YOLO 权重 | **否**（只读推理） |
| 标签用途 | 仅本因果诊断 + 决策 |

标注统计：60/60 侧均为 `FULL` 且有 `tight_bbox_xyxy`。

---

## 二、实验设置

| 项 | 值 |
|---|---|
| 帧 | 槽 77 审计 30 帧 × L/R |
| O | 人工 tight bbox + pad 1.2 |
| Y | 槽 77 同帧 YOLO 框 + pad 1.2（有则跑） |
| W2.4 / W4.0 | 腕带中心 ×2.4 / ×4.0 + pad 1.2 |
| 过门角 | `conc≥0.45` 且 `vis≥0.5`（**无** top-6 回退） |
| 产物 | `crops/` `overlays/` `heatmaps/` `per_instance.csv` |

注：CSV 中旧列 `target_frac_proxy` 因「bbox/ (bbox×pad)」恒≈0.833，**已作废**；尺度请看绝对 `crop_side` / `box_w,box_h`。

---

## 三、机器指标（绝对尺度 + raw 过门）

| source | n | box 最大边中位 px | crop_side 中位 px | n_pass 均值 | empty 率 | max_conc 中位 | n_pass≥6 | n_pass≥4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **O** | 60 | **140** | **168** | 0.80 | **51.7%** | 0.736 | **0%** | 3.3% |
| Y | 14 | 120 | 145 | 1.14 | 21.4% | 0.813 | 0% | 0% |
| W2.4 | 60 | 266 | 320 | 0.50 | 63.3% | 0.791 | 0% | 0% |
| W4.0 | 60 | **444** | **533** | 0.80 | 41.7% | 0.640 | 0% | 1.7% |

O 的 `n_pass` 直方图：`{0:31, 1:17, 2:8, 3:2, 4:1, 5:1}` —— 没有一例凑满 6 角。

配对 O vs W4.0（60 对）：n_pass 持平（O 更好 18 / 相等 21 / 更差 21）；但 **max_conc：O 平均高约 0.06**，说明紧框让峰更尖，仍不足以形成多通道过门。

O 分侧：L n_pass 均值 1.03；R 仅 0.57（右腕更难）。

---

## 四、目检摘要（overlays）

- Oracle 绿框贴在腕上 Action4 时，仍常见 `pass=0`（例：`overlays/O/f00000_L_O.jpg`、`f00225_L_O.jpg`）。
- O crop（`crops/O/`）目标占比合理；W4 crop（`crops/W4.0/`）目标很小，背景含牛仔/网格/整手。
- 高 `maxC` + 低 `n_pass`：网络在真实纹理上能起**单个**峰，但 8 通道固定编号联合不过门 —— 与文档「fixed-ID PCK 仅 0.48 / 缺 objectness」一致。

---

## 五、对破局路线的强判断

1. **尺度错位是真的**（168 vs 533），所以 D0 紧框检测仍要做。  
2. **但尺度修好后 G3 仍然垮**，所以「只训局部 YOLO/CenterNet、冻结旧 G3」会重演「有紧框、无可用八角」。  
3. 生产里靠 top-6 + PnP 把 `n_corners` 凑成 6，会掩盖本实验暴露的真实 raw 失败；**必须删除 top-6 强制回退**。  
4. 合规底线不变：本目录真实标签只服务诊断，Stage C 仍用 **SYNTH_ONLY** 正负配对与提案匹配尺度。

---

## 六、建议立即执行（P1 起）

1. 立项 G2 v4 / G3 v4（按破局文档 §五 §六）：objectness + center + fixed 8 heatmap；hard-neg 反事实；尺度桶对齐 detector 合同。  
2. 并行设计腕带 canonical 局部 detector 数据合同（与 G3 crop 同一 pad/占比）。  
3. 改 G5 推理：去 top-6；先画 raw/拒识 EMPTY；PnP 旁路。  
4. 修订 G4b 门禁：fixed-ID 主门 + hard-neg holdout FPR。

---

## 七、文件索引

```text
SPEC.json / PROTOCOL.md / DO_NOT_TRAIN.md
labels/labels.jsonl          # 60 人工紧框 REAL_EVAL_ONLY
frames/ crops/ overlays/ heatmaps/
per_instance.csv
logs: ../../../logs/g5d_oracle_infer.log
```
