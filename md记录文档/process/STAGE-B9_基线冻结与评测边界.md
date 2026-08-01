# STAGE-B9：基线冻结 / 标签契约 / 结构 Oracle（第一轮）

> 日期：2026-07-31  
> 状态：S0–S2 已跑完；硬结构头 **暂停**；轻量 soft-face 推理在测  
> 基线：B8.12a（已冻结）

---

## 一句话结论

真实 legacy「完整八点」**不满足射影长方体**；合成数据上 Oracle 完美。因此 **不能** 按硬四点补全头开训。破局应转向：标签契约（ignore 不可见）+ 可见面驱动的软补全/联合头 + 时序，而不是信任 real_adapt/val/final 的 amodal GT。

---

## S0 基线冻结 — 完成

| 产物 | 路径 |
|---|---|
| 基线冻结 | `data/05_test/B9_BASELINE_FREEZE.json` |
| 独立评测边界 | `data/05_test/B9_INDEPENDENT_SPLIT.json` |
| Schema | `data/03_network/action4_bb8_schema_v1.json` |

独立段锁定：`B9_indep_seg_A` = 帧 **1597–1999**（403 帧，当前 mix 零标签）。尚无新视频，结果只能称域适配，不能称跨视频泛化。

禁止：继续扫 B8.12 超参 / box-EMA；把 hard/spaced holdout 叫独立测试。

---

## S1 标签契约 — PASS

| 产物 | 路径 |
|---|---|
| 迁移脚本 | `scripts/03_network/migrate_b9_label_contract.py` |
| 新 manifest | `data/03_network/bb8_b9_label_contract_v1/` |
| 审计 | `data/05_test/COMPARE_B9_S1_label_contract.json` |

域统计与规划一致：

- synth：560/560 完整 8 点监督  
- hard/spaced：0 完整 8 点，平均约 5.5–6.3 可见监督  
- adapt/val/final：多数「满 8」，但标了 `legacy_possibly_guessed_amodal=true`

契约：`visibility` / `supervision_mask` / `corners_2d_amodal` 分离；**禁止**对无坐标角压空热图。审计 **0 issues / PASS**。

---

## S2 结构 Oracle — FAIL（关键破局信息）

| 产物 | 路径 |
|---|---|
| 脚本 | `scripts/05_test/audit_face_completion_oracle.py` |
| JSON | `data/05_test/COMPARE_B9_oracle_face_completion.json` |
| 可视化 | `data/05_test/VIEW_B9_oracle_good_bad.jpg` |

### 主结果（GT 四点面 + 每图最优 q）

| domain | median px | PCK@10 | 含义 |
|---|---:|---:|---|
| synth_current_v5 | ~0 | 100% | 真投影，结构可表达 |
| real_adapt | 8.7 | 54% | 未过闸 |
| real_val | 12.1 | 41% | 未过闸 |
| real_final | 15.7 | 26% | 未过闸 |
| hard/spaced | — | — | **0** 个完整相对面，Oracle 无法验相对面 |

弱透视固定 `e`：真实 median ~11px；合成 ~5.2px。

B8.12a 预测锚面 + 最优 q：真实/合成均明显变差（锚点噪声被结构放大）。

### 深挖诊断

- 锚面四点自拟合残差 ≈ **0**（面内共面/矩形投影自洽）  
- 相对面最优 q 残差 median ≈ **12px**（相对面坐标与同一长方体矛盾）  
- hard/spaced：**75/75** 至少有一个完整可见面，但无相对面 GT  

→ legacy 人工「猜的不可见角」不能当结构真值；硬结构头会学噪声或在视频里把错钉死。

### 闸门决策

`FAIL_OR_INSUFFICIENT` → **暂停硬射影结构替换头**。保留可选的 center+offset / soft-face 软约束。

---

## S2 后续轻量试探：soft-face 推理 — **HELPFUL**

脚本：

- `scripts/05_test/soft_face_complete.py`
- `scripts/05_test/compare_b9_soft_face_vs_raw.py`
- 静态对比：`data/05_test/COMPARE_B9_soft_face_vs_raw.json`
- 独立段视频：`VIEW_B9_S2_raw_indepA.mp4` / `VIEW_B9_S2_softface_indepA.mp4`
- 视频对比：`data/05_test/COMPARE_B9_softface_video_indepA.json`

只在低证据角上，用高置信四点面 + 可见深度边估计的 `e` 做软融合；高证据角不动。

### 静态真实 crop（107 实例）

| 指标 | raw | soft | Δ |
|---|---:|---:|---:|
| visible mean px | 12.96 | 12.44 | **-0.53** |
| PCK@10 | 0.763 | 0.749 | -0.014 |
| cross / inst | 3.26 | 2.64 | **-0.62** |
| collapse / inst | 0.243 | 0.150 | **-0.09** |
| applied ratio | — | 81% | — |

hard/spaced 上交叉与塌缩下降最明显；可见定位几乎不伤。

### 独立段视频 1597–1999（stride2, 200 处理帧，399 实例）

| 指标 | raw | soft | Δ |
|---|---:|---:|---:|
| cross / inst | 3.54 | 2.75 | **-0.79** |
| collapse / inst | 0.373 | 0.296 | **-0.078** |
| soft applied | — | 349/399 (87%) | — |

视频结构非法率下降与静态一致；这是当前最快可落地的破局补丁（推理侧，无需重训）。

---

## 破局方向（基于 S0–S2 证据）

1. **立刻有效**：训练改契约 — 不可见 = ignore，不再空热图；推理低峰用 soft-face，不强制当真点。  
2. **结构**：只做 soft / center-offset，不做 hard replace；不要用 adapt/val/final 的满 8 点当相对面监督。  
3. **数据**：hard/spaced 已有完整可见面（75/75）— 适合「可见面锚定」；若要验 amodal，需另标 30–50 帧多帧一致的完整八点，放独立段。  
4. **暂缓**：SAM2 / DINOv2 / 参考 Transformer，直到单帧可见身份与非法结构率先改善。

---

## 破局落地（0801 续推）

### 时序 e 消融（indepA）

| 变体 | cross | collapse | step |
|---|---:|---:|---:|
| raw | 3.54 | 0.373 | — |
| soft e_temporal=0 | **2.63** | 0.243 | 46.1 |
| soft e_temporal=0.65 | 2.73 | **0.221** | **44.7** |

→ 交付默认 **`e_temporal=0`**（结构合法率优先）；时序 e 暂不默认。

### 全长交付视频 — **SOFT_FACE_FULL_HELPFUL**

| 指标 | raw 全长 | soft-face 全长 | Δ |
|---|---:|---:|---:|
| cross / inst | 3.96 | **2.93** | **-1.04** |
| collapse / inst | 0.395 | **0.231** | **-0.164** |
| corner step mean | 81.0 | **76.4** | **-4.6** |
| applied | — | 2398/2752 (87%) | — |

- soft：`VIEW_B9_B8.12a_softface_all8_ema0_full.mp4`
- raw 同口径：`VIEW_B9_B8.12a_raw_metrics_all8_ema0_full.mp4`
- 对比：`COMPARE_B9_softface_full.json`
- 用法：`data/05_test/DOC_最新用法.md`

---

## 下一执行项

- [x] 全长 soft-face 交付视频  
- [x] 时序 e 消融（不默认开启）  
- [x] 全长 raw 同口径 metrics 对照 JSON  
- [ ] 可选：object_present gate（无目标不画八点）  
- [ ] 独立段补 amodal 关键帧（结构验收用）

---

## soft-face 交付版本（0801 更新）

| 版本 | 状态 | 全长 cross | collapse |
|---|---|---:|---:|
| v1 | 上一冻结 `STAGE-B9_softface_v1_frozen/` | 2.93 | 0.231 |
| **v1.4** | **当前交付** `STAGE-B9_softface_v1.4_frozen/` | 2.96 | **0.206** |

规则：清晰帧大位移须结构收益；默认 `--soft-face-version v1.4`。
