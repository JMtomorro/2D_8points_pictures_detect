# 0731 日记：BB8 真实域过夜训练、独立复核与完整视频

> 对应总台账：`md记录文档/规划/0730晚上过夜训练.md`  
> 主结论：训练流程和评测基础明显完善，但现有少量人工真点不足以安全重训；
> GLB线技术效果较好但许可受限，正式成果切回“current/B3b + 亚像素 +
> 刚体门控”，另提供透明的时序展示版。

## 一、先修评测和数据，而不是直接开训练

旧人工标签共有38个crop，实际存在：

- 同一检测实例的 `full_det` / `det` 重复；
- 同一视频时间帧跨训练、验证；
- padding固定为1.35；
- 出画角点被迫落在图像边缘；
- 背面不可见角依靠人工推测。

新增：

```text
scripts/03_network/build_bb8_v3_target_mix.py
```

脚本把旧crop点映射回原视频全图，再按1.20重新裁切，删除6个完全重复实例，
最终得到32个真实实例：

| 分段 | 视频帧范围 | 实例数 |
|---|---:|---:|
| real_adapt | <1000 | 18 |
| real_val | 1000～2399 | 10 |
| real_final | ≥2400 | 4 |

合成侧保留450 train + 80 synth_val。所有同帧实例只进入同一分段；
final由训练器明确排除。数据审计：

```text
data/03_network/bb8_v3_target_mix_pad120/audit.json
data/03_network/bb8_v3_target_mix_pad120/VIEW_real_pad120_labels.jpg
```

## 二、训练与推理代码更新

新增BB8-v3最小训练器：

```text
scripts/03_network/train_corner_heatmap_v3.py
```

完成：

- 修复v2中热图分辨率实际固定64的问题；
- 支持64/128热图；
- 5×5局部soft-argmax亚像素解码；
- `corner_valid` masked loss；
- SciPy真Hungarian身份诊断；
- 真实样本加权采样；
- real_val选模、synth_val守门、final禁止加载；
- 可冻结backbone并保持BN统计冻结；
- 配置、历史、曲线、分域预测完整保存。

同步更新：

```text
scripts/05_test/infer_crop_pose.py
scripts/05_test/infer_manifest_corners.py
scripts/05_test/run_video_rigid_box.py
scripts/05_test/audit_real_corner_eval.py
```

旧checkpoint仍兼容，v3 checkpoint可自动读取热图尺寸与解码方式。

## 三、五组重训练的正负结论

统一基线在新1.20 crop上：

- real_val mean 16.12 px，PCK@10 55.7%；
- real_final mean 41.89 px，PCK@10 25.0%，non-id 50%。

不训练、只用局部亚像素解码：

- real_val mean 15.64 px，PCK@10 62.0%；
- real_final mean 41.75 px，PCK@10 28.1%。

重训练：

| 实验 | real_val mean | real_final mean | 判断 |
|---|---:|---:|---|
| E1 HM128/高真实权重 | **12.32** | 51.99 | 小val过拟合 |
| E2 HM64/高真实权重 | 14.60 | 58.18 | 最差 |
| E3 HM128/低真实权重 | 15.17 | 45.86 | 仍退化 |
| E4 冻结backbone | 15.40 | 47.22 | 仍退化 |
| E5 合并adapt+val固定2ep | — | 46.23 | final-fit无效 |

这是今晚最重要的负结果：如果只看E1的12.32 px，会错误宣布训练成功；
独立后段证明它把少量视角记住了，却降低了跨时间泛化。

因此：

- 不发布任何v3权重替换现有合规生产权重；
- 不继续围绕这32条人工实例扫学习率；
- 旧GLB-B3style是技术效果主模型，但许可审计后只保留研究对照；
- 亚像素解码是当前唯一不伤final的本体改进。

## 四、固定视频与crop消融

固定 `start400/stride2/240帧/B1c/占位K`：

| 方案 | 刚体框 | gated | reproj mean | jump P90 |
|---|---:|---:|---:|---:|
| E0 / pad1.20 | 284 | 181 | 40.10 | 29.52° |
| E1 / pad1.20 | 263 | 202 | 42.36 | 48.05° |
| E5 / pad1.20 | 280 | 185 | 41.27 | 30.31° |
| **E0 / pad1.35** | **305** | **160** | **38.82** | **28.81°** |

旧权重原本按1.35数据训练，视频也验证1.35更合适。训练集重裁1.20是为了
试验更紧crop，并不构成强制旧模型推理改为1.20的理由。

## 五、时序展示试验与发现的关联错误

新增 `rigid_track`：

- 最近中心双实例关联；
- PnP reproj门控；
- 45°旋转创新门控；
- SE(3) EMA，当前姿态权重0.45；
- 最多2个输出帧短时保持；
- 新测量画黄色，保持姿态画橙色并标 `held`。

初版仍沿用“按x排序，单检测永远放slot0”，当仅剩右实例时会错误继承左轨迹。
该错误被静帧接触表发现后修复，并增加最小关联断言。

修复后固定片段：

- 292个新姿态；
- 88个显式hold；
- 13个大创新拒绝；
- 接受测量 jump P90 18.05°。

它让展示更连续，但hold不是新识别，不能拿“292+88”宣称检测/位姿通过380次。

## 六、完整95秒成果

诚实测量版：

```text
data/05_test/VIEW_B6_best_safe_localdecode_full.mp4
```

时序展示版：

```text
data/05_test/VIEW_B6_temporal_track_full.mp4
```

两者均为H.264、1280×970、95.10秒、1425帧。测量版保守隐藏低质量姿态；
时序版另有456次橙色短时保持和65次创新拒绝，jump P90为21.12°。

以上两份是GLB技术研究版，不是最终合规交付。

## 七、许可审计与合规主线补跑

GLB内部metadata明确写有：

```text
shapegen = tencent/Hunyuan3D-2mv/hunyuan3d-dit-v2-mv-turbo
texgen   = tencent/Hunyuan3D-2
```

Hunyuan3D-2官方社区许可限制使用其输出改进其他AI模型，因此“GLB渲染图
→ 训练ResNet/BB8”不能无条件标为合规。Sketchfab对应页面公开API又显示
`isDownloadable=false / license={}`，也不能作为授权依据。

正式主线改为：

```text
current程序化工程Mesh
→ current/v4/v5合成
→ B3b角点权重
→ local_softargmax
→ padding1.20
```

完整合规测量版：

```text
data/05_test/VIEW_B6_compliant_b3b_measurement_full.mp4
```

- 1791个新姿态、961个门控；
- jump median/P90 = 13.19°/43.75°。

完整合规时序版：

```text
data/05_test/VIEW_B6_compliant_b3b_track_full.mp4
```

- 1676个接受的新姿态；
- 530次橙色hold、115次创新拒绝；
- 接受测量jump median/P90 = 11.17°/24.69°。

完整审计：

```text
md记录文档/合规/0731模型数据与许可审计.md
```

为继续验证合规线能否改进，又用current/v5合成数据构建无GLB的
`bb8_v3_current_target_mix_pad120`，并以B3b初始化做10 epoch冻结backbone微调。
best epoch2虽令real_val从22.84改善到21.92 px、PCK@25从75.9%升到81.0%，
但real_final从42.65恶化到45.46 px，PCK@10从12.5%降到9.4%。C3因此拒绝发布。

这使“不要继续扫参”的判断不再只依赖GLB：current合规线也复现了同样的
小验证集过拟合。

统一结果和可视化：

```text
data/05_test/COMPARE_B6_overnight.json
data/05_test/COMPARE_B6_provenance_audit.json
data/05_test/VERIFY_B6_delivery.json
data/05_test/VIEW_B6_video_compare.jpg
data/05_test/VIEW_B6_real_predictions_compare.jpg
data/05_test/VIEW_B6_best_full_stills.jpg
data/05_test/VIEW_B6_temporal_track_full_stills.jpg
data/05_test/VIEW_B6_compliant_measurement_full_stills.jpg
data/05_test/VIEW_B6_compliant_track_full_stills.jpg
```

## 八、没有夸大的边界

1. 当前K是占位诊断值，PnP框只能说明几何自洽，不能证明度量6D准确；
2. final只有4实例，只够发现明显退化，不足以证明模型达到高精度；
3. 现有人工GT中不可见角有猜测，绿色线也不是绝对真值；
4. 视频展示中门控会隐藏错误，时序版还会短时保持旧姿态；
5. 目前可以展示“严格刚体、一定稳定性、全流程跑通”，不能宣称“论文级稳定6D位姿”。

## 九、下一步（已被 §十 覆盖）

原计划优先相机标定与自动 6D GT。老师澄清后见 §十。

## 十、老师澄清 · 目标改回 2D 角点（晚间）

老师明确：**只要图像上的 2D 八角点检测；不要 PnP；不要相机标定。**  
对齐 `background.md` 步骤 3～5。B6/B7 刚体与自标定降为演示对照。

冻结文档：

```text
md记录文档/规划/0731目标冻结_二维角点检测.md
md记录文档/process/STAGE-B8_二维角点检测猛攻.md
md记录文档/process/主线进度总览.md
```

主线下一刀：

1. 完整 95s **2D 角点线框**视频（非刚体 PnP）；  
2. **pad1.20** 重建难帧队列并补标可见角；  
3. 有新真点后再微调——**禁止无新标签扫参**。

## 十一、难帧可见角已标完并微调（下午）

- 新标 **24** / top32（8 张空检跳过）；平均可见 5.5 角，`visib→corner_valid`。  
- Mix：`bb8_v3_b8_hard_mix_pad120`；权重：`corner_heatmap_v3_b8_hard_pad120/best.pt`。  
- 相对 B3b：`real_final` 42.7→31.5 px、PCK@10 12.5%→31%；hard_holdout PCK@10 0→45%；`real_val` 略退。  
- 候选视频：`VIEW_B8_corners_2d_hardft_full.mp4`；对照 `COMPARE_B8_b3b_vs_hardfinetune.json`。

## 十二、二维主线独立复核：B8 有增益，但暂不宣布最终权重

老师的新要求已经完全落实：主线只看二维角点，不算 PnP，不依赖相机内参。
当前完整链路是：

```text
RGB → B1c YOLO → pad1.20 crop → 8通道heatmap
    → local-softargmax → 8个二维角点 → 原视频线框
```

对照证明 B8-hardft 在 `real_final` 和 `hard_holdout` 的定位上明显改善，但仍有三个边界：

1. `real_val` 从 22.8 px / 39.2% 退到 24.9 px / 36.7%；
2. `hard_holdout` non-id 仍为 75%，说明困难角点身份没有真正解决；
3. holdout 只有 4 张、22 个可见角，且来自同一连续视频的相邻晚段。

因此，把 B8-hardft 写成“正式角点权重已经切换”过早。更准确的结论是：

> B8-hardft 是当前困难视角效果更好的候选模型；正式选择必须等待独立测试协议。

### 训练/测试边界重新暴露

`background.md` 明确把 `head_left_rgb_raw.mp4` 定义为目标测试数据，但 B1c、B3b、
B8-hardft 均使用过该视频的人工框或角点标注参与训练/验证。当前完整视频可以证明
目标域适配有效，却不能直接证明纯合成训练到未见目标视频的泛化。

下一次与老师沟通时应优先确认：

> 目标视频是否允许抽取少量帧进行人工标注和域适配？如果不允许，当前 B1c/B3b/B8
> 只能作为适配实验，需要改用纯合成或另拍真实视频训练，并把目标视频完整保留测试。

### 视频展示不能代替原始预测

当前 B3b 和 B8-hardft 两份 95 秒视频均使用 `EMA=0.55`。这属于平滑展示，不是纯逐帧
模型输出；左右槽位仅按 x 排序，单检测时还存在错误继承另一个实例的风险。

后续固定：

1. `EMA=0` 为正式原始识别视频；
2. `EMA=0.55` 只作为展示版；
3. 需要平滑时，先做中心距离或 IoU 实例关联；
4. 2D 指标一律基于无 EMA 的逐图预测。

## 十三、迭代 B8.1 负结果 → B8.2

B8.1 假设「高清 GLB489d 合成外观能继续抬真域 2D」**不成立**：

- `real_val` 24.9→32.2 px；holdout 46→54；
- 合成 val non-id≈96%（碎体 mesh → 脏 mask/crop）；
- **不切换权重**；对照见 `COMPARE_B8.1_glb489d.json`。

B8.2：停追 mesh；中心距离双实例关联 + 时间间距独立评测队列
`real_corner_indep_spaced_*`；迭代卡见 `规划/0731迭代B8.1-B8.11.md`。
