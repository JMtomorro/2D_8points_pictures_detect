# 2026-08-01 工作日记

> 承接 0731：B8.12a spaced 重标 + 可见性/互斥线已证明「补难帧有用」，但视频仍飞点/交叉/塌缩。  
> **上午主线：B9 第一轮闸门（S0–S2）→ soft-face 落地；下午/晚间主线：S9.3 时序条件化（E3→fuse），交付仍锁 H1。**  
> 晚间总盘点见 **§三十三**。  
> 规划：`md记录文档/规划/0731_B9…`（上午）+ `md记录文档/规划/0801_下一次飞跃瓶颈与时序条件化训练规划.md`（下午）  
> 过程：`md记录文档/process/STAGE-B9_基线冻结与评测边界.md`

---

## 〇、今日结论（先读这段）

### 一句话

**硬射影结构头不能开训——真实 legacy「满 8 点」本身就不满足长方体投影；当前真正落地的破局是推理侧 soft-face（可见面锚定 + 软修低证据角），全长视频交叉 −26%、塌缩 −42%。**

### 证据

1. **S2 Oracle**：合成 gt+最优 q → median≈0、PCK@10=100%；真实 adapt/val/final → median 8.7/12.1/15.7px，未过闸。  
2. **深挖**：锚面四点自拟合≈0，相对面最优 q 仍偏 ~12px → 猜的不可见角与同一长方体矛盾。  
3. **soft-face**：静态/独立段/全长一致改善结构非法率，可见定位几乎不伤。  
4. **S1b**（契约 + `invis_hm=0` 短训）：val 略好，hard non-id 变差 → 单独关空热图不够当破局。  
5. **时序 e=0.65**：抖动略降，交叉略升 → **不默认开启**。

### 今日冻结决策

| 做 | 不做 |
|---|---|
| B8.12a + `--soft-face`（`e_temporal=0`）作推荐交付 | 硬结构 replace / 四点→q 开训 |
| 标签契约 ignore 不可见（空热图禁止） | 再扫 B8.12 超参 / box-EMA |
| 独立段 1597–1999 只验收不进训练 | 把 hard/spaced holdout 叫独立测试 |
| 暂缓 SAM2 / DINO / 参考 Transformer | 信任 adapt/val/final 的猜 amodal 当结构 GT |

---

## 一、B9-S0：基线与评测边界

产物：

- `data/05_test/B9_BASELINE_FREEZE.json` — 冻结 B8.12a ckpt / 参数 / 视频  
- `data/05_test/B9_INDEPENDENT_SPLIT.json` — 独立段 **1597–1999**（403 帧，零标签）  
- `data/03_network/action4_bb8_schema_v1.json` — 角点编号 schema  

尚无新 Action4 视频，结果只称**域适配**，不称跨视频泛化。

---

## 二、B9-S1：标签契约 — PASS

脚本：`scripts/03_network/migrate_b9_label_contract.py`  
数据：`data/03_network/bb8_b9_label_contract_v1/`  
审计：`COMPARE_B9_S1_label_contract.json`（0 issues）

字段拆开：`visibility` / `supervision_mask` / `corners_2d_amodal`。  
hard/spaced 无坐标角 = **ignore**，不再压空热图。  
adapt/val/final 标 `legacy_possibly_guessed_amodal`。

---

## 三、B9-S2：结构 Oracle — FAIL（关键负结果）

脚本：`scripts/05_test/audit_face_completion_oracle.py`  
产物：`COMPARE_B9_oracle_face_completion.json`、`VIEW_B9_oracle_good_bad.jpg`

| domain | gt+最优q median | PCK@10 |
|---|---:|---:|
| synth | ~0 | 100% |
| real_adapt | 8.7 | 54% |
| real_val | 12.1 | 41% |
| real_final | 15.7 | 26% |
| hard/spaced | — | 无完整相对面可验 |

hard/spaced：**75/75 有完整可见面**，但无相对面 GT → 适合「可见面锚定软补全」，不适合硬 Oracle 验收。

**闸门：暂停硬结构头。**

---

## 四、破局补丁：soft-face（验证通过并落地）

实现：

- `scripts/05_test/soft_face_complete.py`
- `run_video_cube_overlay.py --soft-face [--soft-face-e-temporal]`

### 静态真实 crop（107）

| 指标 | raw | soft | Δ |
|---|---:|---:|---:|
| vis mean px | 12.96 | 12.44 | −0.53 |
| cross/inst | 3.26 | 2.64 | −0.62 |
| collapse/inst | 0.243 | 0.150 | −0.09 |

### 独立段 indepA（200 处理帧）

| 变体 | cross | collapse | step |
|---|---:|---:|---:|
| raw | 3.54 | 0.373 | — |
| soft e=0 | **2.63** | 0.243 | 46.1 |
| soft e=0.65 | 2.73 | **0.221** | **44.7** |

### 全长视频（1425 帧，2752 实例）— `SOFT_FACE_FULL_HELPFUL`

| 指标 | raw | soft-face | Δ |
|---|---:|---:|---:|
| cross/inst | 3.96 | **2.93** | **−26%** |
| collapse/inst | 0.395 | **0.231** | **−42%** |
| corner step | 81.0 | **76.4** | **−5.7%** |
| applied | — | 2398/2752 (87%) | — |

### 推荐交付

```text
data/05_test/VIEW_B9_B8.12a_softface_all8_ema0_full.mp4
```

对照：

```text
data/05_test/VIEW_B9_B8.12a_raw_metrics_all8_ema0_full.mp4
data/05_test/COMPARE_B9_softface_full.json
```

命令见：`data/05_test/DOC_最新用法.md`

```bash
python scripts/05_test/run_video_cube_overlay.py \
  --corner-ckpt data/04_train/corner_heatmap_v3_b8_12a_from11a/best.pt \
  --soft-face --soft-face-e-temporal 0.0 \
  --ema 0 --vis-draw-mode all --crop-padding 1.20 \
  ...
```

---

## 五、尝试过但不够的方向

### B9-S1b 短训（契约 + `invis_hm_weight=0`，from 12a）

`data/04_train/corner_heatmap_v3_b9_s1b_no_invis_hm/`（best=epoch1）

| domain | 12a mean/non | S1b mean/non |
|---|---:|---:|
| real_val | 31.8 / 20% | 29.8 / 20% |
| hard_holdout | **13.8 / 25%** | 14.3 / **50%** |
| spaced_holdout | 26.3 / 50% | 25.2 / 50% |

→ 弱增益，hard 身份变差；**不替换交付权重**。

### 跨帧 e 时序融合

有抖动收益，但交叉回升 → 默认 `e_temporal=0`。

---

## 六、今日产物清单

| 类型 | 路径 |
|---|---|
| 日记 | `md记录文档/日记/0801.md`（本文） |
| 过程 | `md记录文档/process/STAGE-B9_基线冻结与评测边界.md` |
| Schema / 契约 | `action4_bb8_schema_v1.json`、`bb8_b9_label_contract_v1/` |
| Oracle | `COMPARE_B9_oracle_face_completion.json` |
| soft vs raw | `COMPARE_B9_softface_full.json`、`COMPARE_B9_soft_face_vs_raw.json` |
| 交付视频 | `VIEW_B9_B8.12a_softface_all8_ema0_full.mp4`（v1 冻结交付） |
| 用法 | `data/05_test/DOC_最新用法.md` |

---

## 七、下一步（按杠杆）

1. **可选立刻**：`object_present` gate — 无目标/仅腕带帧不强制画八点。  
2. **数据**：独立段标 30–50 帧多帧一致 amodal 八点，专供结构验收（不进训练选模）。  
3. **网络**：仅当单帧身份仍卡死时，再评估 center+offset 软联合头；继续暂缓完整参考 Transformer / SAM2。  
4. **禁止回退**：不要因观感再扫 box-EMA 或硬结构 replace。

---

## 九、更正：soft-face safe 试跑数字不如 v1，已复原

用户指出：不要只听观感就改交付；**先看全长数字**。

| 版本 | cross | collapse | applied | 处理 |
|---|---:|---:|---:|---|
| **v1 softface** | **2.93** | **0.231** | 87% | **恢复为交付** |
| raw | 3.96 | 0.395 | 0 | 对照 |
| safe 试跑 | 3.95 | 0.392 | 4% | 归档，不交付 |

- 外层交付仍为：`VIEW_B9_B8.12a_softface_all8_ema0_full.mp4`
- 冻结备份：`data/05_test/stages/STAGE-B9_softface_v1_frozen/`
- safe 试验：`stages/STAGE-B9_softface_safe_trial/`
- 代码已复原到 v1 行为（`soft_face_complete.py`）

纪律：好结果先备份 → 再改 → 全长数字优于备份才替换。

---

## 十、一句话收束

> 0801：Oracle 停硬结构；soft-face **v1** 全长指标成立并冻结；片头观感问题另开实验，不得在无更好数字前覆盖 v1。

---

## 十一、soft-face 近端迭代板（数字验收）

在 v1 冻结上试了 v1.1 / v1.2 / v1.3：

| 版本 | 全长 cross | collapse | 片头 disp | 晋升？ |
|---|---:|---:|---:|---|
| v1 | **2.93** | **0.231** | 25.2 | **交付** |
| v1.1 | 3.85 | 0.376 | 17.6 | 否 |
| v1.2 | 3.72 | 0.356 | 18.1 | 否 |
| v1.3 | 3.18 | 0.227 | 23.6 | 否（cross+8.5%） |

结论：限制大位移能减轻片头改歪，但会吃掉全长结构收益。**未替换交付。**  
对照：`COMPARE_B9_softface_v1_board.json`；候选视频在 `stages/STAGE-B9_softface_v1_candidates/`。

---

## 十二、soft-face v1.4 晋升（结构收益门控）

在 v1.1–v1.3（硬位移帽）全部未过闸后，改走 **v1.4**：

- 仍算完整 v1 提案（不大帽砍位移）
- 清晰帧（≥6 高置信 & collapse=0）且 max_disp>28：仅当 cross↓ 或 collapse↓ 才采纳
- 另：collapse 变差一律回退

| 版本 | 全长 cross | collapse | 片头 open_disp | 结论 |
|---|---:|---:|---:|---|
| v1 | 2.93 | 0.231 | 25.2 | 上一冻结 |
| **v1.4** | **2.96（+1%）** | **0.206（−11%）** | 24.8 | **晋升交付** |

交付外层已替换；备份：`stages/STAGE-B9_softface_v1.4_frozen/`；CLI 默认 `--soft-face-version v1.4`。  
说明：片头位移仅略降，观感未必明显；晋升依据是**全长 collapse 明显更好、cross 近平**。


---

## 十三、B9.1 过夜攻坚（同日晚间→凌晨，原误标 0802）

> 按 `md记录文档/规划/0801_B9.1局部错点与遮挡时序过夜攻坚.md` 执行。  
> **冻结 soft-face v1 不得被覆盖**；外层交付若仍是 v1.4，也不得在未过闸时替换。

### 13.1 执行入口

```bash
bash scripts/05_test/run_b9_1_overnight.sh
# 日志: data/05_test/_runtime/B9_1/
# 产物: data/05_test/stages/STAGE-B9_1_temporal_trial/
```

主看：

1. `OVERNIGHT_SUMMARY.md`
2. `COMPARE_B9_1_ALL.json`
3. 各 `T*/CONTACT.jpg`
4. `FINAL_CAUSAL.mp4`（若生成）
5. 冻结目录 SHA256 是否仍一致（`INPUT_HASHES.json`）

### 13.2 过夜真实结果（已跑完）

主摘要：`data/05_test/stages/STAGE-B9_1_temporal_trial/OVERNIGHT_SUMMARY.md`

**可靠度校准（S2）**

- AUROC ≈ **0.870**，enabled=True（过 0.65 闸）

**局部闸门**

| 候选 | pass_local | 要点 |
|---|---|---|
| T2 | True | 片头/clear 保护过；button step_norm 未达 −20% |
| **T3** | **True** | button_A/B step_norm_p95 相对 v1 下降 ≥20%；held=0 |
| T4 | False | held_rate 在 button 约 24–25%（>20%），按规划拒 |
| T5 | False | 本夜 offline 等同 causal 在线路径，未做真正双向重渲染 |

**全长（选 T3 → FINAL_CAUSAL.mp4）**

相对冻结 soft-face v1：

- cross **2.928 → 2.308**
- collapse **0.231 → 0.078**
- held=0，lost_false_draw=0
- 全长回归闸：**PASS（数字）**

**明确未自动晋升**

- **未覆盖** `STAGE-B9_softface_v1_frozen`
- **未替换**外层交付视频
- 必须人工看接触表：`VIEW_B9_1_ALL_CONTACT.jpg`、各 `T*/CONTACT.jpg`
- 提醒：cross/collapse 变好 ≠ 身份一定正确；片头右侧错点以接触表肉眼为准

**D1 短训**

- 未跑（T3 局部过闸；规划：不过拟合遮挡时才 D1）

### 13.3 验收清单

- [ ] S0–S7 DONE 标记齐全或失败原因写明
- [ ] 片头接触表：右侧错点是否仍出现
- [ ] button_A / button_B：`step_norm_p95` / held / 是否“假稳”
- [ ] 收尾：lost 是否仍乱画
- [ ] clear_control 未被修坏
- [ ] 全长相对 v1 freeze 是否不过退
- [ ] **未**覆盖 `STAGE-B9_softface_v1_frozen`

### 13.4 T3.1 扣扣子/桌布跟进（同日上午）

针对用户反馈：扣扣子段差、中间易飘到桌布。

实现：`--temporal-structure t3.1`

- track-break：大残差时清空时序记忆，禁用 temp_blend
- bg_suppress：低 peak / 高交叉时不画（宁缺毋滥）
- 严格关联仅在 t3.1 启用

对照 `T3_1_bg_gate/COMPARE_T31_vs_T3.json`：

- button_A：画框 224→135（抑制 87），step_norm_p95 0.357→0.277
- 全长：cross 略好，step 更好，collapse 略差（约 +10%）→ **未晋升替换 T3**
- 请看：`T3_1_bg_gate/FINAL_T31.mp4` 与 `CONTACT.jpg`（相对 T3）

当前推荐：

- 结构数字主看 **T3**（`FINAL_CAUSAL.mp4`）
- 抗桌布幻觉试看 **T3.1**（会空白帧，属有意降级）

---

## 十四、指标释义与 T3.2（同日上午续）

### 指标含义（视频结构评测）

| 指标 | 含义 |
|---|---|
| cross / inst | 线框边“交叉”次数均值；越大越像乱麻/穿模 |
| collapse / inst | 角点对过近（塌缩）次数均值；越大越像挤成一团 |
| step_norm_p95 | 相邻帧角点位移 / 检测框对角线的 P95；越大越跳 |
| meshes_drawn | 实际画出八角框的实例数；下降可能是故意不画（抑制幻觉） |
| soft_face_skip_ok / bg_suppress | 本轮里近似“因低证据抑制绘制”的次数 |
| held_rate | 靠复制历史框撑住的比例；过高=假稳 |

### T3.2
在 T3.1 上：**抑制时保留检测轨迹**，减轻重捕获抖动。对照 `T3_2_soft_reset/COMPARE_T32.json`。
D1 遮挡蒸馏暂缓：合格满八点伪标签不足 50。

---

## 十五、T3.2 定为试验新版 + 指标再提升路线

用户确认 T3.2「差不多也可作为新版」。已冻结：`stages/STAGE-B9_1_T3.2_frozen/`，外层别名 `VIEW_B9_1_T3.2_temporal_full.mp4`。

后处理边际已薄；下一刀按杠杆见当日讨论（检测抗桌布 → 补 amodal 短序列 → 轻量参考/时序条件化；D1 暂缓因伪标签不足）。

---

## 十六、T3.2 + det-evidence-gate（① 检测二次过滤）

实现：YOLO 取 top-K=5 → 角点 forward 算 `peak_mean` → `score=0.45*det_conf+0.55*peak_mean` → 滤掉弱峰/畸形框 → 保留 ≤2 再进 T3.2 关联。

对照目录：`stages/STAGE-B9_1_temporal_trial/T3_2_det_gate/`（vs `T3_2_soft_reset`）

| 项 | T3.2 | T3.2+DG |
|---|---|---|
| full cross | 2.234 | **2.224** |
| full collapse | 0.0852 | **0.0822** |
| full step_p95 | 0.234 | **0.222** |
| full rejected | — | 512 |
| clear_control | 同 | **同**（未修坏） |

闸：结构全过；button_A 实例数下降（222→168）、bg_suppress 88→25（弱框提前在 det 侧砍掉）。接触表：`T3_2_det_gate/CONTACT.jpg`。

**已晋升试验交付**：冻结 `stages/STAGE-B9_1_T3.2_det_gate_frozen/`，外层 `VIEW_B9_1_T3.2_det_gate_full.mp4`。未覆盖 soft-face v1 / 旧 T3.2 freeze。

下一步仍按原路线：② amodal≥50 才开 D1；③ 轻量时序/参考条件化。

---

## 十七、② D1 闸门审计 + ③ T3.3 轻量上一帧先验

### ② D1 数据审计（FAIL，暂缓训练）

脚本：`scripts/05_test/mine_d1_amodal_candidates.py`  
产物：`stages/STAGE-B9_1_temporal_trial/D1_amodal_mine/`

| 来源 | 数量 |
|---|---|
| 手工满八点且全可见 | **38** |
| contract 非猜测满八点 | **0** |
| 自动严格（8点 rel≥0.75） | **0** |
| 自动软候选（7/8，待人工确认） | 98（已导出 40 张 review） |

**D1 闸门：FAIL**（清晰底座 ≈38 < 50）。请优先人工确认 `D1_amodal_mine/todo_confirm_full8.txt`（约需再确认 ≥12 张满八点）。

### ③ T3.3（S8-lite 推理先验）— 已过闸晋升

`--temporal-structure t3.3`：低可靠角先向上一帧 crop-norm 先验靠，再跑结构候选；叠加 det-gate。

相对 T3.2+DG 全长：cross **2.224→2.195**，collapse **0.082→0.076**，step **0.222→0.219**；clear 同步略好。

交付：`VIEW_B9_1_T3.3_det_gate_full.mp4`，冻结 `STAGE-B9_1_T3.3_det_gate_frozen/`。

---

## 十八、D1 人工复核 + ④ T3.4 固定参考形状

### 满8点是什么（澄清）

不是「画面上刚好看见 8 个角」，而是：**8 个角都有可信坐标**（看不见的也要标出 amodal 位置）。  
之前说的「再确认约 12 张」= 凑满闸门 50（50−已有手工全可见 38），不是另一套神秘标准。

用户看 `D1_amodal_mine/CONTACT_candidates.jpg`：大约只有 **5** 张合格 → D1 仍 FAIL，继续暂缓。

### ④ T3.4（2 张编号参考形状先验）

`--temporal-structure t3.4 --ref-bank ref_bank_v1.json`（片头左右手各 1 张满八点）。

相对 T3.3 全长：cross 2.195→2.194，collapse **0.076→0.073**，step 0.219→0.221（略升但过闸）；`ref_shape` 选中 83 次。

已晋升试验交付：`VIEW_B9_1_T3.4_ref_full.mp4` / `STAGE-B9_1_T3.4_ref_frozen/`。增益偏薄；后处理杠杆基本见顶。

---

## 十九、05_test 外层整理（按类型分仓）

外层杂物已收拢：

| 目录 | 用途 |
|------|------|
| `data/05_test/result/video/` | 可播视频 |
| `data/05_test/result/picture/` | 图 / 接触表 |
| `data/05_test/result/metrics/` | COMPARE / 指标 JSON |
| `data/05_test/labels/` | 标注与 crop |
| `stages/STAGE-outer_cleanup_0801/` | 过期片段与中间 COMPARE |
| `_runtime/` | 缓存 |

入口：`data/05_test/result/CURRENT.md`、`data/05_test/README.md`。  
关键旧路径保留软链；代码仍在 `scripts/05_test/`，过程记录仍在 `md记录文档/`。

---

## 二十、0801 飞跃规划落地：GLB 审计 + S9.0/S9.1

### GLB `osmo_action_4.glb`

- 路径：`data/01_mesh/stages/glb_files/osmo_action_4.glb`（仅 ~1140B）
- 审计：`data/01_mesh/stages/candidates/osmo_action_4_audit/` → **不可用**（Draco required、BIN 空、0 mesh）
- **不升** `data/01_mesh/current`；需无 Draco 重导出 STL/OBJ/PLY

### S9.0 闸门结论（已完成）

| | H0 T3.4 | H1 | H2 |
|--|--------:|---:|---:|
| source_switch/100f | 101.75 | **56.84** | 56.35 |
| step_norm_p95 | 0.2206 | **0.2188** | 0.2188 |
| cross | 2.1935 | 2.2021 | 2.2009 |
| collapse | 0.0728 | 0.0782 | 0.0782 |

- 数值闸 **H1/H2 均过**；选 **H1** 晋升试验交付
- 视频：`result/video/VIEW_B9_1_T3.4_H1_full.mp4`
- 冻结：`stages/STAGE-B9_1_T3.4_H1_frozen/`
- 接触表：`result/picture/CONTACT_S9_0_T34_vs_H1.jpg`
- **此后停止继续叠后处理**；主线 → S9.1 人工 schema 签字 → 多帧 amodal

### S9.0 实现说明

实现：
- `scripts/05_test/soft_face_temporal_v2.py`：`candidate_family` + H1/H2 迟滞；track_break / bg_suppress / LOST 清空
- CLI：`run_video_cube_overlay.py --family-hysteresis {off,h1,h2}`
- 评测脚本：`scripts/05_test/run_s9_0_family_hyst.sh`
- 输出根：`data/05_test/stages/STAGE-B9_1_temporal_trial/S9_0_family_hyst/`

### S9.1（骨架已落，待 HUMAN 签字）

- 人工定义：`data/03_network/action4_bb8_schema_v1_HUMAN.md`
- 协议：`md记录文档/规划/0801_S9.1_多帧amodal标注协议.md`
- stub 工具：`scripts/05_test/label_amodal_sequence.py`
- **未签字前不开大批 amodal 标注 / 不开 D1 训练**

---

## 二十一、飞跃主线进度盘点 + E1 弱标签试点

### 规划完成度

| 项 | 状态 |
|----|------|
| S9.0 / E0-H | **完成**（H1 晋升） |
| S9.1 schema 签字 | 草案，**未完成** |
| S9.1 amodal 80–120 | **未开始** |
| S9.1 hard-neg 挖矿 | 弱标签 120/120/112，**待人审** |
| E1 objectness 正式 | **未过闸**（弱标签试点） |
| E2 / E3 | 未开始 |

### 弱标签 E1 试点（不可晋升）

- 挖矿：`data/03_network/bb8_s9_amodal_sequence_v1/objectness_mine_v0/`
- 接触表：`data/05_test/result/picture/CONTACT_S9_objectness_mine_v0.jpg`
- 训练：`data/04_train/corner_s9_e1_objectness_weak_pilot/`
- 结论：弱 val 上 ABSENT 精度可冲高，但 PARTIAL↔CLEAR 混淆；**标签启发式不可信 → FAIL 正式闸**
- 状态板：`stages/STAGE-S9_temporal_conditioned/STATUS.md`

### 突破点判断

飞跃瓶颈测试 **没有完**。后处理支线已关闭。真正突破仍卡在：
1) 人工确认 objectness 三类作物；2) 签 schema；3) 多帧 amodal。
代码/挖矿已铺好，等人审即可开正式 E1。

---

## 二十二、HUMAN schema 签字开工

用户确认 `action4_bb8_schema_v1_HUMAN.md` 已签（OK / 0801）。

已落地：
- objectness_v1：CLEAR86 + PARTIAL85 + ABSENT80；其中 **111 种子免审**（来自既有 real_corner），**140 待键盘纠标**
- amodal batch1：**30 crops** 已切好
- 工具：`audit_objectness_crops.py` / `label_amodal_crops.py` / `bootstrap_objectness_v1.py` / `prepare_amodal_batch1.py`

下一步：用户跑纠标 + amodal；完成后正式训 E1（不再用弱标签试点冒充过闸）。

---

## 二十三、Objectness 纠标完成 + E1 正式训（未过闸）

- 审计完成：251 张，pending=0；CLEAR166 / PARTIAL67 / ABSENT**18**
- 正式 E1：`data/04_train/corner_s9_e1_objectness/` best acc≈0.82
- 闸门 **FAIL**（ABSENT prec 85.7%、PARTIAL rec 61%；CLEAR rec 100%）→ **不晋升**
- 原因：负样本过少 + PARTIAL/CLEAR 边界难
- 下一步：开 amodal batch1；并计划补 ABSENT 后再重训 E1

---

## 二十四、Amodal batch1 收口 + 继续加厚

- 用户完成 amodal batch1：**27/30**；3 张无相机跳过（button_A 1139/1180/1260）
- 已打包：`bb8_s9_amodal_sequence_v1/amodal_batch1/`（train19/val8，接触表已导出）
- 注意：首批 visibility/supervision 多为全 1，遮挡细化可后补
- 已挖 ABSENT round2：**73** 待审（目标把 ABSENT 从 18 拉到 ≥80 后重训 E1）
- 已切 amodal batch2：**26** crops 待标

---

## 二十五、batch2 收口 + E1 重训 + E2 正信号

- Amodal 合计 **48**（batch1 27 + batch2 21）；跳过 8 张无相机/略过
- Objectness 合并 r2 → **324**（ABSENT 18→**38**）
- E1 重训仍 **FAIL 闸**（ABSENT 91.7% 接近 95%；CLEAR/PARTIAL 未达标）不晋升
- E2 amodal 微调 vs B8.12a（val19）：mean 25.3→**17.7**，PCK@10 0.49→**0.61**
- 结论：标签驱动路线开始有效；需继续加厚 ABSENT + amodal，再视频对照

---

## 二十六、拉回规划主线：落地 S9.3 PriorEncoder 架构

用户指出陷入补训循环；已纠正。

- 实现 `s9_temporal_model.py`：PriorEncoder + center/offset/residual/vis/obj（§9）
- 训练入口 `train_corner_temporal_center_offset.py`：E2（零 prior）与 E3（prior 混合）主变量对照
- 清单 `s9_3_manifest`：161 条（amodal+real），**不以 E1 ABSENT 凑数挡路**
- Stage-A 8epoch：架构跑通；offset 仍弱；E3 尚未展现相对 E2 的优势（符合「先把结构训起来」）
- 下一步：Stage-B 解冻 + 真序列 prior + 视频三路候选，而不是再开 ABSENT 纠标轮次

---

## 二十七、Stage-B 刀 + 真序列 prior + button_A 短视频

按规划推进，不补标。

- 序列 prior：`train_with_seq_prior.jsonl`（23/142 有相邻帧）；val 17/19
- E2 Stage-B：hm_mean 27→**21**，PCK@10 0.46→**0.51**；offset 仍 ~3%
- E3 Stage-B：val 身份仍弱于 E2（prior 覆盖稀）
- button_A 短视频：
  - **E3 heatmap** cross 3.57 / collapse 0.12 ≫ E2 heatmap（5.91 / 7.09）→ 视频上 prior 有用
  - E2 offset step 爆炸；E3 offset 尚可但未过闸
  - T3.4 仍最优（cross 2.16）→ **不晋升**
- 对照：`COMPARE_STAGE_B.json`；视频：`short_button_A/E2|E3/VIEW_s9_short.mp4`
- 下一刀：**加厚 seq prior + 专训 offset**，不是 ABSENT 循环

---

## 二十八、加厚 prior + offset 专训

- prior：train **23→142/142**（amodal23 + real_crop 103 + synth16）；val 仍 17/19 真映射
- 模型：offset `tanh` 有界 + `--focus-offset`（w_off=40）
- Val：E2_off hm_pck **0.566**；E3_thick hm_pck **0.526**（相对 Stage-B 0.40 回升）
- button_A：E3_thick **offset** cross **2.45** / collapse **0.08**（T34=2.16/0.06）；不再爆炸
- **仍不晋升**（val off_pck~4%、视频 step 仍高）
- 对照：`COMPARE_ITERATIONS.json`

---

## 二十九、锁定主线深度推进 → E3_deep

选定最有效果的一刀只往下挖：`E3 + thick prior + bounded offset`。

- 锁定声明：`LOCKED_KNIFE.md`
- 加长训练：`data/04_train/corner_s9_e3_deep/best.pt`（32ep，combo 选点）
- 评测修：短视频 prior 按双手分轨；身份对照绕开 PriorEncoder/fuse 污染
- **身份**：相对 B8.12a hm mean 25.3→**18.7**，PCK@10 0.487→**0.605**
- **谱系**：hm_pck 0.40→0.53→**0.61**；off_mean 76→63→**50**
- **button_A offset**：cross **2.30**（T34 2.16）；step 348→**207**（仍远差 T34≈42）
- 视频：`e3_deep/button_A|clear_control/VIEW_s9_short.mp4`
- 对照：`COMPARE_E3_DEEP.json` — **不晋升**

---

## 三十、E3_stable：降跳动深化

用户反馈：开头更好但整体缭乱；并问 H1「临摹」vs E3「自研感」。

- 定位：H1=老师线交付；E3=规划飞跃主线（可训时序），不是乱跑新逻辑
- 训练：`L_temporal=0.25` + soft structure → `corner_s9_e3_stable`（hm_pck 0.605→**0.625**）
- 推理：IoU track + EMA0.35
- 全片：step **235→35**（≈H1）；cross 3.09→**2.61**（H1=2.20）仍不晋升
- 视频：`VIEW_S9_E3_stable_full_heatmap.mp4`；对照 `COMPARE_E3_STABLE.json`

---

## 三十一、全量补 YOLO 框 + E3_stable2

- 用户要求：全量必须画 YOLO 框，替换旧片
- 已替换：`result/video/VIEW_S9_E3_stable_full_heatmap.mp4`（黄框 YOLO + 绿 BB8）
- 续训 `e3_stable2`：更强 temporal；全片 cross **2.61→2.59**；自适应 EMA 减轻死滞后感
- 仍不晋升（相对 H1 cross 2.20）
- 对照：`COMPARE_E3_STABLE2.json`

---

## 三十二、E3_fuse：规划 §9.2 uncertainty 融合

会话曾中断；已收尾转码+指标。

- 实现 `p_temporal = α·hm+(1-α)·prior`（α=visibility）
- ckpt：`corner_s9_e3_fuse/`；视频：`VIEW_S9_E3_fuse_full.mp4`（含 YOLO）
- 全片：**step 37→27（优于 H1 35）**；cross 2.59→**2.49**（H1=2.20）仍不晋升
- 对照：`COMPARE_E3_FUSE.json`

---

## 三十三、晚间总盘点（0801 收工 · S9.3 飞跃线进展）

> 规划：`md记录文档/规划/0801_下一次飞跃瓶颈与时序条件化训练规划.md`  
> 状态：`data/05_test/stages/STAGE-S9_temporal_conditioned/STATUS.md`  
> 对照：`data/05_test/result/metrics/COMPARE_E3_FUSE.json` 等

### 1. 现在怎么判断「最好」

必须拆成两层，不能混谈：

| 层 | 当前最优 | 说明 |
|----|----------|------|
| **交付层** | **T3.4 + H1** | 老师 B8.12a + 时序后处理；全片结构闸仍最优；可交作业 |
| **网络试验层** | **E3_fuse（heatmap / p_temporal）** | 规划飞跃主线阶段最优；扣扣子段观感明显好于早期 E3；**未晋升** |

用户观感核对（晚间）：

- **整体延迟仍偏高**：主要来自 prior 融合 + 角点 EMA（用历史换稳定），不是 YOLO 被去掉。
- **「变化变慢」≈ 稳定有实货**：帧间乱跳下降（step 大幅改善），但跟手会钝。
- **扣扣子段确实好不少**：与 button_A 短段/遮挡场景预期一致，是 E3 最该赢的区间。
- **全片综合仍觉得 H1 更干净**：对，cross 结构闸 H1 仍赢。

**收工判决：交付继续 H1；E3_fuse 记为阶段性正信号，不替换 H1。**

### 2. H1 与 E3 是什么关系（避免「临摹 vs 自研」误解）

| | H1 / T3.4 | E3 系列 |
|--|-----------|---------|
| 性质 | 老师 **B8.12a** 线上的后处理升级（soft-face→T3.4→family hysteresis） | 规划写明的**下一次飞跃**：可训练「上一帧后验条件化」网络 |
| 像什么 | 临摹老师方法并磨到可交付 | 换赛道做结构性创新（有「自研感」是正常的） |
| 角色 | **当前交付底线** | **阶段试验**，过闸前不得覆盖 H1 frozen |
| 流程 | RGB→YOLO→B8.12a heatmap→T3.4/H1→画框 | RGB→YOLO→E3 TemporalCornerNet(+prior)→heatmap/fuse→(IoU/EMA)→画框 |

E3 **不是**另起炉灶乱发明，而是 `0801` 规划 §9 的主突破方案；H1 也不是失败，而是安全回退与对照基线。

### 3. 今日 S9.3 主线谱系（同一刀加深，非四散探索）

纠正：下午曾陷入「补 ABSENT→重训 E1」循环，已按用户要求拉回规划创新本体。

```text
架构落地 E2/E3 Stage-A
  → Stage-B + 真序列 prior（稀）
  → 加厚 prior（23→142）+ offset 有界
  → 锁定单刀 E3_deep（身份抬升）
  → E3_stable（L_temporal + IoU + EMA，降跳动）
  → 全量补 YOLO 黄框
  → E3_stable2（更强 temporal + 自适应 EMA）
  → E3_fuse（§9.2 p_temporal = α·hm+(1-α)·prior）★ 当前网络线顶点
```

关键权重与视频：

| 版本 | ckpt | 代表视频 |
|------|------|----------|
| 交付 H1 | B8.12a + T3.4/H1 | `result/video/VIEW_B9_1_T3.4_H1_full.mp4` |
| E3_deep | `corner_s9_e3_deep/best.pt` | `VIEW_S9_E3_deep_full_heatmap.mp4`（早期全片，乱跳） |
| E3_stable / stable2 | `corner_s9_e3_stable*` | 曾替换为带 YOLO 全片 |
| **E3_fuse** | `corner_s9_e3_fuse/best.pt` | **`VIEW_S9_E3_fuse_full.mp4`**（当前试验全片，含 YOLO） |

说明：`VIEW_S9_E3_stable_full_heatmap.mp4` 晚间已同步为 fuse 全片内容，避免只开旧名看到过期版本。

### 4. 关键数字对照

#### 4.1 Val 同编号身份（amodal val，第一优先级）

| 模型 | hm mean ↓ | hm PCK@10 ↑ |
|------|----------:|------------:|
| B8.12a heatmap | 25.3 | 0.487 |
| E3_deep | 18.7 | 0.605 |
| E3_stable | 17.5 | **0.625** |
| E3_fuse | 17.1 | 0.612 |

→ 相对老师单帧网络，**身份有明确提升**；offset 头仍弱（PCK@10≈3–6%），观感主看 heatmap/fuse。

#### 4.2 全片结构/连续性（stride=2，网络线 vs 交付）

| 版本 | cross ↓ | step ↓ | 备注 |
|------|--------:|-------:|------|
| E3_deep raw | 3.09 | 235 | 开头尚可，整体缭乱 |
| E3_stable (+EMA) | 2.61 | 35 | 跳动压到≈H1 |
| E3_stable2 | 2.59 | 37 | 小幅；自适应 EMA |
| **E3_fuse** | **2.49** | **27** | step **优于 H1**；cross 仍差 |
| **H1 交付** | **2.20** | 35 | 结构闸冠军 |

E3 闸门目标（规划 §13.4）：full cross ≤2.20 等 → **fuse 未过，不晋升**。

### 5. 规划条目完成度（相对一开写的飞跃方案）

| 规划项 | 状态 |
|--------|------|
| S9.0 候选迟滞 H1 | ✅ 过闸并交付 |
| S9.1 HUMAN schema + amodal/objectness 标注 | ✅ schema 签字；amodal≈48；objectness 324 |
| S9.2 E1 objectness | ⚠ 试点 FAIL，未接视频 suppress（合规） |
| S9.3 PriorEncoder + E2/E3 | ✅ 架构与训练入口落地 |
| 真序列 prior / 加厚 | ✅ 覆盖从稀到满（含 real/synth） |
| L_temporal / soft structure | ✅ stable 起启用 |
| §9.2 uncertainty 融合 p_temporal | ✅ **E3_fuse 落地** |
| center-offset 身份过闸 | ❌ 仍弱 |
| E3 全视频+新视频晋升闸 | ❌ cross 未过；无 blind 新视频 |
| S9.4 参考条件化 | ⏸ 未开（等 E3 证明） |

**相对「只有后处理边际收益」的起点：有比较大的阶段性提升**（可训时序网络从无到有，全片从 step=235 到 27，button 段观感改善）。  
**相对「替换 H1 交付」：还不够**——主要差在结构 cross 与延迟/跟手平衡，以及 offset/身份硬闸。

### 6. 工程与流程纪律（今日踩过的坑）

1. **评测指标错位**：短时用 cross 当主读数会误导；须优先 same-id PCK，结构只守门。  
2. **可视化曾只画点、不画 YOLO**：检测仍在跑；已改为黄框 YOLO + 绿 BB8。  
3. **mp4v 在 Cursor 播不了 / 超大分辨率 OOM**：已统一 H.264、缩小分辨率。  
4. **长任务中 Cursor 会话中断**：fuse 训练完后转码曾断，已补收尾。  
5. **一次一主变量**：加厚/专训曾并行过，后改为锁定 E3 单刀加深。

### 7. 稳定 vs 延迟（给明天自己看的话）

当前「稳定」成分：

- 网络：prior 条件化 + temporal/structure/fuse 损失  
- 推理胶：IoU 双手跟踪 + EMA / 自适应 EMA + `p_temporal` 融合  

因此：

- **稳定**：少闪、少整框乱跳、扣扣子更好 —— 真。  
- **延迟**：历史权重大，跟手钝 —— 也真；**部分稳定是用变慢换来的**，还不是理想的「高置信跟手、低置信才信历史」。

明日若继续同一主线：优先把稳定性更多收进网络/自适应 α（高峰值时少信 prior），压延迟，同时冲 cross→2.20；**不要**回头开 ABSENT 补标循环，也**不要**未过闸就覆盖 H1。

### 8. 一键路径（收工清单）

```text
交付全片：data/05_test/result/video/VIEW_B9_1_T3.4_H1_full.mp4
试验全片：data/05_test/result/video/VIEW_S9_E3_fuse_full.mp4
试验权重：data/04_train/corner_s9_e3_fuse/best.pt
指标板：  data/05_test/result/metrics/COMPARE_E3_FUSE.json
规划：    md记录文档/规划/0801_下一次飞跃瓶颈与时序条件化训练规划.md
状态：    data/05_test/stages/STAGE-S9_temporal_conditioned/STATUS.md
```

---

## 三十四、S10 规划落地：可微 G1 过闸（PCK）

审读并采纳 `0801_可微闭环逐角置信图校正破局规划.md`：诊断准、纪律对；风险是一次铺太开 → **本轮只兑现 G1**。

### 文档评价（摘要）

- **优点**：抓住真实因果（argmax 断梯度、visibility≠置信、142 prior 不真、训练≠闭环、指标奖励稳错）；G0→G1→G2→G3 顺序正确；明确不做 Mesh/EMA/硬射影。
- **风险**：全文像 3–5 天工程包；若并行开 K/图会再次发散。执行收口：先 G1，数据线不够不开 G2。

### Phase0 审计（已证实）

见 `audit_gradient.json`：hard 断坐标梯度；soft 恢复；旧 hm 放大 ×4096；hard-fuse 只训 α/visibility。

### G1 结果

| | mean ↓ | PCK@10 ↑ |
|--|-------:|---------:|
| E3_fuse | 17.07 | 0.612 |
| G1 | **16.30** | **0.618**（hist 0.625） |

- v1 失败：fuse 仍像素² → 崩盘  
- v3：crop 归一化 + soft-argmax + 按 mean 选点 → **按规划 OR 条件过 G1**  
- **不晋升 H1**；G2/G3 不开

权重：`data/04_train/corner_s10_g1_diff/best.pt`  
对照：`COMPARE_S10_G1.json`；状态：`STAGE-S10_diff_causal_graph/STATUS.md`

下一刀：Phase0 prior/泄漏止血 + zero/GT/causal；短视频 raw 关 EMA。

---

## 三十五、S10 Phase0 收口：数据线堵住 G2

已完成 prior 审计、三模式评测、button_A/clear_control **raw（关 EMA/fuse）**。

### Prior 质量

| 项 | 结果 |
|----|------|
| amodal gap≤5 | **0** |
| real_crop 中位 gap | **40**（仅 7 条 ≤5） |
| PARTIAL vis 全 1 | 32/32 |
| track_id | 全 0 |
| 路径泄漏 | 0 |
| 序列跨 split | clear_control / button_A_dense |
| **G2 准入** | **FAIL** |

### zero / GT / causal（G1，val 序列）

| 模式 | mean | PCK@10 |
|------|-----:|-------:|
| zero | 17.11 | 0.559 |
| GT | **16.39** | **0.605** |
| causal | 17.21 | 0.579 |

→ prior 有用；闭环会回退（exposure bias）。

### raw 短视频（无 EMA）

| | button_A cross | step |
|--|---------------:|-----:|
| G1 | **2.69** | 173 |
| fuse | 2.85 | 171 |

无胶时 step 仍 ~170，印证全片 step=27 大量靠 EMA。

**判决：不开 G2。** 下一刀 = 返修 PARTIAL + 真近邻序列。  
对照：`COMPARE_S10_PHASE0.json`

---

## 三十六、Phase1 数据打包（待人工标注）

### raw 视频位置

- button_A G1：`data/05_test/stages/STAGE-S10_diff_causal_graph/button_A_g1_raw/VIEW_s9_short.mp4`
- button_A fuse：`.../button_A_fuse_raw/VIEW_s9_short.mp4`

### 已备好两套标注包

1. **PARTIAL 可见性返修**（32 张）：`data/05_test/labels/s10_partial_vis_relabel/`  
   工具：`relabel_s10_visibility.py`（只改 v/i）
2. **真序列**（20 段 gap2–5）：`data/05_test/labels/s10_true_sequence/`  
   crops 已导出；用 `label_amodal_crops.py` 满标

启动命令见 `STAGE-S10_diff_causal_graph/STATUS.md`。标完再合并重训。

---

## 三十七、无标注优先路线（用户抉择）

标注包冻结备用。已推：

| 刀 | 结果 |
|----|------|
| adapt-α 无 EMA | step↓ cross炸 → FAIL |
| **no-label-gate**（α+轻EMA） | button_A cross **2.30** step **9.5** → 当前最好无标短片 |
| G1.5 过滤 prior 重训 | PCK 降 → FAIL |

请先看：`button_A_g1_nolabel_gate/VIEW_s9_short.mp4`  
拖尾不可接受再回归标 A。对照：`COMPARE_S10_NOLABEL.json`

---

## 三十八、无标门控否决 → 回归标注 A

用户判定 `nolabel_gate` **延迟太烂，不要**。该推理预设冻结为负结果，不再叠加。

回归：`s10_partial_vis_relabel`（32 张只改 v/i）。标完再合并重训，**默认 raw/G1，不加门控 EMA**。

---

## 三十九、Pack A 合并 + G1_vis

用户标完 32 张；已合并（PARTIAL vis 全 1→0）。重训 `corner_s10_g1_vis`（无门控）。

- PCK 0.618→0.586（略降）  
- causal mean 17.21→**16.34**（闭环改善）  
- button_A raw≈G1；视频：`button_A_g1_vis_raw/VIEW_s9_short.mp4`  
不晋升；请看遮挡段观感。

---

## 四十、目标锁定超 H1 → 开 Pack B1

用户确认 G1_vis 观感尚可，最终要超 H1。  
路径：B 真序列 → 闭环重训 → G2 所学 K（禁 EMA 门控）。

本步：优先标 `todo_B1_priority.txt`（button_A/B + clear_control）。  
说明：`data/05_test/labels/s10_true_sequence/README_B1.md`

---

## 四十一、G2-lite（零新标 SS+K）+ H1 外壳对照

- ckpt：`corner_s10_g2_gate_ss`（resume G1_vis；禁 EMA）
- button_A raw：2.81→**2.69** / 171→166（微好）；clear：2.63→2.82（略差）
- H1 外壳（同 draw 框）：G1_vis cross **2.36**≈H1 2.20，step 94≫35；gate 不优于 G1_vis
- 对照：`COMPARE_S10_G2_GATE_SS.json` / `COMPARE_S10_H1_SHELL.json`
- 视频：`button_A_g2_gate_ss_raw/VIEW_s9_short.mp4`
- **不晋升**；要超 H1 仍需 Pack B 真序列，而非零标 gate

---

## 四十二、Pack B1 首刀（真 prior 映射）

进度：button_A **32/32 齐**；button_B 部分；clear 未标。  
打包：`pack_s10_B1_true_sequence.py` → prior 经 full-frame 映射，`dm_mean≈26.5`（旧未映射≈117）。  
注意：当前 B1 标签 **vis 全 1**（PARTIAL 未按角打 v）——角点仍可用，遮挡监督弱；请后续补 v/i。  
整段 holdout：`q03`/`q05` 为 val。  
训练中：`corner_s10_b1_true`（resume G1_vis，g1-preset，禁 EMA）。

结果（首刀，未晋升）：
- true_val causal 16.96→**16.47**
- button_A raw 2.812→**2.763**（微好）；clear 无标 → 略差
- 对照：`COMPARE_S10_B1_TRUE.json`；视频 `button_A_b1_true_raw/`
- 继续标完 B1（尤其 clear）+ 用 `v`/`i` 修遮挡角，再重训 / 开 G2

---

## 四十三、B1 齐套 + 前50 vis 补标 → b1_vis 刀

- 前50 vis_fix 已合并（mean vis 6.58，0 全1）；后26仍可扫
- 全12段打包：`prior_dm≈23`；ckpt `corner_s10_b1_vis`
- holdout causal 优于 G1_vis（18.5 vs 20.7）
- raw：button_A **2.90**（差于 G1_vis 2.81 / B1_true 2.76）；clear 2.77（亦略差）
- **不晋升**；对照 `COMPARE_S10_B1_VIS.json`

---

## 四十四、later26 vis 合并 + G2 真 prior 所学 K

- later26 全改完，B1 vis_all_ones=0，vis_mean≈6.39
- `b1_full`←`b1_true`；`g2_true_k` = SS + 逐角 K（禁 EMA）
- holdout：q 18.9 < z 20.3（**真 prior 上融合有效**）
- raw button_A：G2 **2.85**/168 vs B1_true **2.76**/171 — step 微好、cross 变差
- **不晋升**；对照 `COMPARE_S10_G2_TRUE_K.json`；视频 `button_A_g2_true_k_raw/`

