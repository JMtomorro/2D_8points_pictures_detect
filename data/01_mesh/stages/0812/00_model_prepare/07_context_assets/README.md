# 0812 Action4 腕部与场景上下文资产 V1

这是一套供后续合成渲染使用的可编辑 3D 上下文资产，补全了测试视频中反复出现的安装结构、灰色腕带与荧光绿包边、白色腕背模块、线缆、左右手臂/手指遮挡，以及格垫、木桌、牛仔服和边缘杂物。

## 目录

- `00_reference/`：视频结构观察记录；不包含视频帧。
- `01_models/`：主 `.blend` 和分组件 `.glb`。
- `02_presets/`：坐标、安装和域随机化参数。
- `03_metadata/`：重载检查、尺寸统计、哈希与交付 QA。
- `04_tools/`：可重复构建与检查脚本。
- `05_result/`：全部由本次 `.blend` 场景用 Cycles 渲染的验收图。

## 应优先使用的文件

- `01_models/action4_wrist_context_master.blend`：权威可编辑场景，保留材质节点、灯光、规范坐标资产和视频式双腕演示布局。
- `01_models/action4_wrist_left_complete.glb`：左腕完整模型，包含 Action4。
- `01_models/action4_wrist_right_complete.glb`：右腕完整模型，包含 Action4。
- `01_models/action4_bottom_mount_and_cable.glb`：只含底座、紧固件与线缆，便于接到其他人体模型上。
- `01_models/wrist_hand_occluder_left.glb`、`...right.glb`：不含 Action4 的遮挡器，可独立控制显隐。
- `01_models/video_context_background_set.glb`：格垫、桌面、简化牛仔服和边缘杂物。

## 坐标与安装约定

所有新增资产使用米制。规范腕部坐标为 `+Z` 从肘部指向手，`+Y` 为腕部外侧，`+X` 为横向。导入现有 Action4 后使用 `0.001` 缩放，并应用：

- 平移：`(0, 0.082, 0)` m
- Euler XYZ：`(-90°, 0°, 0°)`
- 接触：只允许 Action4 CAD 底面接触 58 × 24 × 4 mm 接触垫
- 接触垫顶面与 Action4 底面：`y = 0.0599 m`

完整数值和推荐随机范围见 `02_presets/context_integration_and_randomisation.json`。

## 训练渲染建议

1. Action4 网格是唯一正类；腕带、手、线缆、底座和背景均作为未标注上下文/遮挡物。
2. 每帧独立随机左右腕间距、腕部旋转、手/袖口显隐、牛仔服和格垫显隐、曝光、色温和轻度运动模糊。
3. 遮挡比例建议主要落在 0–25%，少量覆盖到 42%；不要让重遮挡样本占多数。
4. 不要只渲染当前演示姿态。主 `.blend` 中 `wrist_left`、`wrist_right` 是规范资产，`demo_video_like_scene` 只是检查布局。
5. GLB 会保留基础 PBR 材质；追求更真实的织物与皮肤细节时优先直接使用主 `.blend` 的程序材质。

## 适用边界

手部是为检测训练制作的程序化遮挡器，重点是尺度、轮廓和遮挡分布，不是扫描级人体资产；牛仔服也是背景代理模型。因此该包适合投入“上下文随机化 + 遮挡增强”的渲染环节，但不应单独承担最终照片级域匹配。最终训练集仍需加入广泛材质/灯光/镜头随机化，并用独立真实视频做留出评估。

`test_raw_video.mp4` 只用于观察结构和分布，没有把任何真实视频像素贴入材质或背景。
