# 0812 DJI Action 4 三维数据准备与后续接续说明

> 更新日期：2026-08-12  
> 本目录：`data/01_mesh/stages/0812/00_model_prepare/`  
> 项目目标：为 DJI Osmo Action 4 的单目 RGB 实例级位姿估计生成合成训练数据，网络最终预测三维包围盒 8 个角点，并在真实头戴视频上测试。

## 1. 当前结论

截至 0812，**初始三维数据准备已经基本完成，可以进入批量合成数据与标签生成阶段**。现有资产已经覆盖：

- DJI Action 4 主体网格、PBR 材质、亮屏/关屏变体；
- 更真实的多层镜头玻璃、蓝绿 AR 镀膜和镜头圈材质；
- 明确的毫米尺度、坐标系、BOP 网格和三维包围盒 8 角点；
- 测试视频中常见的腕带、底部安装件、线缆、手臂/手掌遮挡；
- 木桌、格纹桌布、牛仔服、墙面和边缘杂物等干扰背景；
- 修正过曝、硬板衣物和过度规则格纹后的 V2 场景；
- 高清母版、视频域匹配版和极端域随机化版的示例与可复现脚本。

这里的“准备完成”指**可用于构建训练集的三维资产已就绪**，并不表示训练数据集已经生成。当前 `06_quality_profiles/` 只有 12 张正式示例图，用于验证渲染质量和确定分布，不应当直接当作完整训练集。

下一阶段还需要完成：批量姿态/相机采样、RGB/掩码/位姿/8角点标签同步导出、数据划分、网络训练，以及在独立真实视频上的定量评估。

## 2. 新对话快速入口

下一位 AI 接手时，建议按以下顺序阅读：

1. 项目背景：`../../../../../background.md`，以及项目根目录的 `算法流程图.png`。
2. 本文：`0812_readme.md`。
3. 目标相机基础模型交付清单：`03_metadata/delivery_manifest.json`。
4. 镜头 V2 说明：`06_lens_v2/README.md`。
5. 最终上下文场景说明：`08_context_assets_v2/README.md`。
6. 安装与随机化参数：`08_context_assets_v2/02_presets/context_integration_and_randomisation.json`。
7. 渲染质量档说明：`08_context_assets_v2/06_quality_profiles/README.md`。

后续工作应优先从以下两个文件开始，而不是从历史版本重新建模：

- **完整可编辑训练场景**：`08_context_assets_v2/01_models/action4_wrist_context_master.blend`
- **单独 Action 4 推荐模型**：
  - 亮屏：`06_lens_v2/01_model/action4_photoreal_0812_lens_v2_screen_on.glb`
  - 关屏：`06_lens_v2/01_model/action4_photoreal_0812_lens_v2_screen_off.glb`

## 3. 目录与版本关系

| 路径 | 内容 | 后续定位 |
|---|---|---|
| `00_source_refs/` | 输入选择、来源血缘、哈希与授权备注 | 溯源保留 |
| `01_model/` | 0812 基础 Action 4：`.blend`、亮/关屏 `.glb`、BOP `.ply`、8角点 | 几何与标签基准 |
| `02_textures/` | 4K 机身贴图、法线/ORM、前后屏幕贴图 | 基础纹理源 |
| `03_metadata/` | 构建报告、回导 QA、交付 manifest、SHA-256 | 基础模型验证依据 |
| `04_tools/` | 基础模型构建和渲染脚本 | 可复现工具，重跑前检查路径 |
| `05_result/` | 基础模型多角度验收图 | 历史外观验收 |
| `06_lens_v2/` | 在不改几何的前提下增强镜头材质 | 推荐单体 Action 4 |
| `07_context_assets/` | 腕部、安装、遮挡和背景 V1 | 历史对照，不是最终首选 |
| `08_context_assets_v2/` | 曝光、衣物、格纹和房间背景优化后的 V2 | **推荐完整训练场景** |
| `08_context_assets_v2/06_quality_profiles/` | 高清母版与两个训练图像版本 | 渲染分布参考与后处理工具 |

演进链为：

`基础 Action 4` → `06_lens_v2 镜头真实感` → `07_context_assets 上下文 V1` → `08_context_assets_v2 最终上下文 V2` → `06_quality_profiles 清晰度与传感器分布`

V1 被保留用于追溯和视觉对比。除非做消融实验，后续不要把 V1 当作主场景继续扩展。

## 4. 已完成的具体工作

### 4.1 Action 4 基础模型

- 规范尺寸：`70.5 × 32.8 × 44.2 mm`。
- 坐标约定：`+X` 向右，`-Y` 指向镜头正面，`+Z` 向上。
- 物体中心接近原点；对象数 34。
- 已移除 10 个退化面；回导检查没有零面积三角形、松散顶点或非有限顶点。
- 亮屏与关屏两个域变体已经导出并通过交付检查。
- `01_model/obj_000001.ply` 用作 BOP/几何基准。
- `01_model/bbox_corners_mm.json` 固定了 8 角点顺序；后续生成标签时不得自行重排。
- `01_model/models_info.json` 保存物体直径和轴对齐包围盒。

注意：模型包含大量开放边界，因此它是**渲染和位姿训练资产**，不是要求完全水密的制造级 CAD；不要仅因为 non-manifold/boundary edge 数量较多就擅自重拓扑，否则可能破坏既有尺度、坐标和标签契约。

### 4.2 镜头 V2

- 加强暗色多层光学玻璃、蓝绿 AR 镀膜、不同深度镜组粗糙度、外盖片、阳极氧化镜头圈和丝印。
- 只修改镜头相关材质，没有修改几何、尺度、UV、屏幕位置或 8 角点定义。
- 构建报告确认修改前后几何签名一致，因此基础 `obj_000001.ply` 和 `bbox_corners_mm.json` 可继续使用。
- 已提供多角度渲染和 24 帧转台验收图。

### 4.3 腕部安装、遮挡和视频上下文

- 补全左右腕灰色腕带、荧光绿包边、白色腕背模块、底部安装垫、紧固件与线缆。
- 提供左右手臂/手掌遮挡器，并允许独立控制显隐。
- 增加格纹桌布、木桌、牛仔服、墙面和画面边缘杂物。
- Action 4 是唯一检测正类；腕带、安装件、手、线缆、衣物和背景均为不标注的上下文/遮挡物。
- V2 的全部分组件 GLB 已通过 Blender 4.2.8 LTS 重载检查，边界均为有限且三轴非零。

安装契约：

- 上下文资产单位为米；Action 4 从毫米模型导入时缩放 `0.001`。
- 安装平移：`(0, 0.082, 0) m`。
- Euler XYZ：`(-90°, 0°, 0°)`。
- 只允许 Action 4 CAD 底面接触 `58 × 24 × 4 mm` 接触垫。
- 接触垫顶面和 Action 4 底面均位于 `y = 0.0599 m`。

### 4.4 V2 真实感优化

- 将预览曝光基线降低约 `0.85 EV`，减少白色格布与肤色高光裁切。
- 用浅灰房间替代大面积纯黑摄影棚背景，并加入轻微广角桶形畸变。
- 格纹底布具备真实曲面褶皱，线条随曲面起伏，而不是完全笔直的平面纹理。
- 牛仔服改为细分布片，加入低频褶皱、厚度、悬空阴影、包边缝线、口袋线、门襟和金属扣。
- 牛仔纹理为无人物的合成纹理，并已打包进主 `.blend`。
- 亮度 QA：V1 近景 `YAVG 176.683 / YHIGH 235`；V2 近景 `155.174 / 205`；V2 牛仔/格纹近景 `155.463 / 205`。

当前剩余的主要 CG 来源是程序化手部的解剖细节、姿态过整齐以及有限的材质/光照组合，而不是此前最明显的过曝和硬板背景。因此下一步的重点应转向批量随机化与真实域评估，不建议继续在固定验收镜头上无限打磨。

### 4.5 两个训练版本与高清母版

位于 `08_context_assets_v2/06_quality_profiles/`：

- `00_hq_master/`：3 张 `2560 × 1952`、RGB 16-bit PNG、Cycles CPU 256 samples 的高清母版。
- `01_video_match/`：3 张 `1280 × 976` 视频域匹配 JPEG，包含降饱和、对比度压缩、轻微模糊、噪声、暗角和 JPEG 压缩。
- `02_extreme_random/`：6 张 `1280 × 976` 困难样本，分别覆盖暗光/偏冷/运动模糊和暖色/高光两类条件。
- `03_compare/`：同视角并排对比图。
- `04_metadata/image_quality_qa.json`：尺寸、位深和 SHA-256 检查，状态为 `pass`。

这 12 张正式图只是质量样例。推荐把同类效果变成**逐帧随机参数**应用于未来批量渲染，而不是重复使用固定图片。

初始训练分布可从“高清干净 20%、视频匹配 60%、极端域 20%”开始；最终比例必须依据真实视频留出集指标调整。清晰度能保留纹理和边缘，但不会单独消除 CG 感。

## 5. 推荐随机化范围

完整数值以 `08_context_assets_v2/02_presets/context_integration_and_randomisation.json` 为准。当前建议包括：

- 左右腕间距：`0.22–0.46 m`；
- 腕部 yaw：`-22°–22°`，roll：`-15°–15°`，pitch：`-12°–20°`；
- 手部出现概率约 `0.82`，袖口约 `0.58`；
- 牛仔背景概率约 `0.62`，格纹背景约 `0.78`；
- 遮挡主要控制在 `0–25%`，少量困难样本扩展到 `42%`；
- 色温 `3400–6800 K`；曝光约 `-1.7–0.35 EV`；
- 焦距 `20–38 mm`；加入少量运动模糊、噪声、暗角、压缩和镜头畸变；
- 格布褶皱幅度 `0.5–5.5 mm`；牛仔服褶皱 `1.5–9 mm`。

应同时采样以下反事实组合：牛仔服与格纹同时出现、只有牛仔服、只有格纹、两者都不出现。不要让固定双腕演示姿态、固定背景或重遮挡样本占据训练主体。

## 6. 下一阶段建议：合成数据和 8 角点标签

建议把 `01_YOLO_train/` 作为下一阶段输出目录，并按以下最小闭环推进：

1. 先从真实测试视频中划分**只用于最终评估**的留出片段，禁止把其像素贴入合成训练背景。
2. 以 V2 主 `.blend` 为场景入口，接入 HCCEPose 的 Blender 渲染流程；不要重新建模。
3. 每帧随机采样相机、Action 4 位姿、左右腕、遮挡、背景、照明和传感器效果。
4. 同步输出 RGB、实例 mask、相机内参、物体到相机位姿，以及 `bbox_corners_mm.json` 中 8 个三维点投影得到的二维坐标/可见性。
5. 明确网络标签格式：项目目标是 8 个角点 heatmap，不要误写成仅有一个矩形框的普通 YOLO 检测标签。
6. 先生成一个小规模 smoke set，检查投影点是否落在正确边缘、遮挡点处理是否一致、亮/关屏模型标签是否完全同构。
7. 小集通过后再批量渲染，并建立 clean、video-match、extreme 三个可追溯分层。
8. 在真实留出视频上报告至少检测成功率、8角点像素误差/PCK、PnP 后的平移和旋转误差，并做有/无上下文随机化的消融。

最关键的验证原则：**每个 2D 角点必须由固定的三维角点和当帧相机/物体变换计算出来，不能根据渲染图人工猜测或用矩形框近似。**

## 7. 搬迁后的已知注意事项

本轮把原来分散在 `0812/01_model`、`0812/06_lens_v2`、`0812/08_context_assets_v2` 等位置的内容统一移入了 `0812/00_model_prepare/`。交付模型和验收图不受影响，但以下历史文件仍记录搬迁前的绝对路径：

- `07_context_assets/02_presets/context_integration_and_randomisation.json`
- `08_context_assets_v2/02_presets/context_integration_and_randomisation.json`
- `07_context_assets/04_tools/build_context_assets.py`、`audit_context_assets.py`
- `08_context_assets_v2/04_tools/build_context_assets.py`、`audit_context_assets.py`
- `08_context_assets_v2/06_quality_profiles/04_metadata/hq_render_manifest.json`

因此：

- 现有 QA/manifest 可作为本次历史交付记录读取；
- 重跑上下文构建或审计脚本前，要先把输入根目录改到 `.../0812/00_model_prepare/`；
- 不要为了“让历史 manifest 好看”而修改其中的旧路径或哈希；重新构建时另写新 manifest；
- `08_context_assets_v2/06_quality_profiles/05_tools/render_hq_master.py` 的输出目录是相对脚本定位的，但仍需用 Blender 打开搬迁后的主 `.blend` 再执行；
- 元数据记录的最后验证版本是 Blender `4.2.8 LTS`。当前 shell 的 `PATH` 未发现 `blender` 命令，自动化前需确认实际 Blender 可执行文件位置。

## 8. 数据来源与泄漏边界

- 主几何继承自此前的在线模型资产，并结合参考图完成材质与结构整理。
- 屏幕纹理裁切来自产品/参考图片；具体来源与哈希见 `00_source_refs/source_lineage.json`。
- `test_raw_video.mp4` 仅用于观察安装结构、遮挡、背景和成像分布；没有把真实视频像素烘焙进模型、材质或合成背景。
- 所有 V2 验收图和质量档图片均来自三维场景；仅明确标注的 V1/V2 对比图左侧来自 V1 三维渲染。
- 上游在线模型的二次分发权尚未确认，当前资产只用于内部科研/考核，不应公开再分发。

## 9. 交付与 QA 索引

- 基础模型交付状态：`03_metadata/delivery_manifest.json` → `PASS`
- 基础模型亮/关屏回导：`03_metadata/reimport_screen_on.json`、`reimport_screen_off.json`
- 镜头材质与几何不变证明：`06_lens_v2/03_metadata/build_lens_v2_report.json`
- 上下文 GLB 重载检查：`08_context_assets_v2/03_metadata/geometry_reload_qa.json` → `all_reload_ok: true`
- V2 曝光检查：`08_context_assets_v2/03_metadata/EXPOSURE_QA.json`
- V2 验收说明：`08_context_assets_v2/03_metadata/DELIVERY_QA.md`
- 质量档检查：`08_context_assets_v2/06_quality_profiles/04_metadata/image_quality_qa.json` → `pass`
- 最终视觉总览：`08_context_assets_v2/05_result/CONTACT_SHEET_V2.png`
- 质量档对比：
  - `08_context_assets_v2/06_quality_profiles/03_compare/PROFILE_COMPARE_EGO.png`
  - `08_context_assets_v2/06_quality_profiles/03_compare/PROFILE_COMPARE_DENIM_GRID.png`

## 10. 给下一位 AI 的一句话任务摘要

**不要继续从零建模；以 `08_context_assets_v2/01_models/action4_wrist_context_master.blend` 为完整场景、以 `01_model/bbox_corners_mm.json` 为唯一 8角点契约，先修正搬迁后的脚本输入路径并生成一个带 RGB、mask、pose 和 8角点投影的小规模可验证数据集，再接入 HCCEPose/目标网络批量训练和真实视频留出评估。**
