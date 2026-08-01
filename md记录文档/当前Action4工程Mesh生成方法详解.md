# 当前 DJI Action 4 工程 Mesh 生成方法详解

> 对应考核流程第一步：给定目标物体图片，得到可用于后续位姿估计流程的三维模型。  
> 当前模型：`data/01_mesh/current/models/obj_000001.ply`  
> 整理日期：2026-07-28

---

## 1. 先把结论说清楚

当前 `data/01_mesh/current/` 中的模型：

- 是真正的三角网格三维模型，可以在 Blender、MeshLab、HCCEPose 中加载和渲染；
- 使用了十张 Action 4 多视角图片作为外形和部件位置参考；
- 使用了 DJI 官方尺寸确定真实比例；
- 由程序构造三维部件、进行体素融合并重新提取封闭表面；
- 不是把 `data/01_mesh/reference/` 中的旧代理模型直接复制过来；
- 不是 TripoSR 最终输出；
- 也不是摄影测量软件将十张图片的像素和相机位姿直接融合出来的模型。

最准确的名称是：

> **基于多视角图片和真实尺寸、通过程序化建模生成的 DJI Action 4 工程代理 Mesh。**

它的目标不是达到厂家 CAD 或影视级模型质量，而是先提供一个尺度、坐标轴、
包围盒和主要非对称结构都可靠的三维物体，支撑后续合成数据和位姿估计流程。

---

## 2. 几种容易混淆的说法

| 问题 | 准确答案 |
|------|----------|
| 它是不是三维模型？ | 是，输出是带顶点、三角面和顶点颜色的 `.ply` Mesh。 |
| 它能不能用于 Blender/HCCEPose？ | 能，已经实际加载并完成 8 帧渲染测试。 |
| 它是不是 TripoSR 生成的？ | 不是。TripoSR 做过实验，但输出形状不合格，未进入 `current/`。 |
| 它是不是十张图片自动融合出来的？ | 不是。图片用于观察结构，当前脚本不估计相机位姿，也不进行多视图像素融合。 |
| 它是不是直接复制旧 reference 模型？ | 不是。当前模型由新的结构化生成脚本独立构造。 |
| 它是不是厂家 CAD？ | 不是。整体尺寸准确，但部件尺寸和细节仍是工程近似。 |
| 它能不能作为考核流程的临时基础？ | 能，适合先推进 HCCEPose、八角点和 PnP 流程。 |

因此，答辩时可以说“参考多视角图片重新构建了一个可渲染的三维工程模型”，
但不能说“TripoSR 自动融合十张图片得到了最终模型”。

---

## 3. 为什么没有直接采用 TripoSR 输出

### 3.1 TripoSR 的作用

TripoSR 是单图三维生成模型。它的基本流程是：

```text
一张 RGB 图片
  → 前景与图像特征编码
  → 网络预测隐式三维表示
  → Marching Cubes 提取表面
  → 输出三角网格 Mesh
```

它一次主要处理一张图片。把十张图片分别输入 TripoSR，通常会得到十个独立
模型，而不是自动得到一个融合后的统一模型。

### 3.2 本次实际遇到的问题

本项目对新图片中的正面斜视角进行了 TripoSR 推理，并把生成结果送入真实的
HCCEPose 渲染流程检查。结果虽然满足“文件能打开、网格封闭”，但出现：

- 机身变成楔形；
- 表面发生明显折叠；
- 厚度和背面结构错误；
- 镜头、屏幕等 Action 4 关键非对称特征不稳定；
- 单图看不到的区域主要依赖生成模型猜测。

这说明“程序成功输出 Mesh”不等于“模型几何可以用于位姿训练”。如果继续
使用这种错误几何生成训练数据，网络会学习错误轮廓，最终影响真实视频测试。

因此：

- TripoSR 仍然是本项目已经复现和验证过的三维生成方法；
- 但它的本次输出没有通过质量门槛；
- 最终 `current` 模型采用结构化工程建模方案；
- 失败的临时输出已经清理，历史 `selected/mesh.obj` 只保留作流程对照。

---

## 4. 当前模型使用了哪些输入

### 4.1 多视角图片

图片目录：

`data/00_raw/photos_reconstruction/DJI_Action_4_real/`

共十张、无重复，覆盖：

- 正面；
- 正面左斜和右斜；
- 左右侧面；
- 背面及背面斜视角；
- 顶部斜视角；
- 底部斜视角。

这些图片用于人工和程序设计阶段确认：

- 机身是圆角长方体；
- 镜头位于正面一侧并明显突出；
- 正面另一侧有小屏幕；
- 背面有大屏幕；
- 顶部有带红圈的按钮；
- 两侧结构不同；
- 底部存在安装区域。

需要强调：当前脚本没有直接读取图片像素并做特征匹配。图片提供的是
**结构依据和目视校验依据**。

### 4.2 真实物理尺寸

采用 DJI Action 4 官方整体尺寸：

```text
长 × 宽 × 高 = 70.5 × 44.2 × 32.8 mm
```

为方便位姿估计，项目统一表示为：

```text
X = 70.5 mm：机身左右/长度方向
Y = 32.8 mm：机身前后/深度方向，正面朝向 -Y
Z = 44.2 mm：机身上下/高度方向
```

尺寸来源记录在模型元数据和验收报告中。

---

## 5. 三维模型具体是怎样生成的

生成脚本：

`scripts/01_mesh_generation/build_action4_structured_reference.py`

### 5.1 建立统一三维坐标系

先规定：

- 模型中心靠近坐标原点；
- `+X/-X` 表示机身右/左；
- `-Y` 是相机正面，`+Y` 是背面；
- `+Z/-Z` 是顶部/底部；
- 所有坐标和部件尺寸都使用毫米。

这样后续 Blender 渲染、BOP 标注、八角点投影和 PnP 使用的是同一套定义。

### 5.2 构造机身主体

机身不是简单的直角立方体，而是使用带圆角的长方体：

- 整体目标尺寸：`70.5 × 32.8 × 44.2 mm`；
- 主体深度近似：`24.8 mm`；
- 圆角半径近似：`3.3 mm`。

脚本使用有符号距离场描述圆角长方体，再通过 Marching Cubes 提取其表面。

### 5.3 根据图片增加非对称结构

随后加入多个三维几何部件：

| 部件 | 构造方式 | 主要作用 |
|------|----------|----------|
| 镜头外壳 | 沿 Y 轴放置的圆柱体 | 形成正面明显突出结构 |
| 镜头金属圈和玻璃 | 多层不同半径的薄圆柱体 | 区分镜头层次和正面方向 |
| 正面屏幕 | 薄长方体区域 | 提供正面左右不对称信息 |
| 背面屏幕 | 薄长方体区域 | 区分正面和背面 |
| 顶部按钮及红圈 | 沿 Z 轴的多层圆柱体 | 区分顶部和底部 |
| 左右侧盖/按钮 | 薄长方体区域 | 减少左右方向混淆 |
| 底部安装区域 | 薄长方体区域 | 提供底部结构提示 |

部分关键工程近似值：

```text
镜头外圈半径       13.8 mm
镜头中心 X/Z      19.2 / 5.2 mm
正面屏幕           26 × 26 mm
背面屏幕           55 × 33 mm
```

这些数值用于形成正确的主要结构关系，不代表厂家零件图纸的精密尺寸。

### 5.4 把多个部件融合成一个封闭模型

如果只把多个几何体简单拼在一起，会出现重叠内部面或多个连通部件。当前流程
采用：

```text
机身和各个部件
  → 拼接为临时几何
  → 按 0.45 mm 间距体素化
  → 填充内部体素
  → 体素并集
  → Marching Cubes 重新提取外表面
  → 修复法线并重新中心化
```

这样最终得到一个单连通、封闭、没有内部空洞的三角网格。

### 5.5 恢复外观区分信息

体素融合后，脚本根据顶点所在的空间区域重新赋予顶点颜色：

- 机身为深灰色；
- 镜头外圈、镜片使用不同深色；
- 前后屏幕使用接近黑色；
- 顶部按钮包含红色环形提示。

这些是用于增强结构辨识度的空间颜色标签，不是从照片恢复出的真实纹理。

### 5.6 输出源 Mesh 和生成记录

输出：

- `action4_structured_reference_mm.ply`：结构化源 Mesh；
- `action4_structured_reference_mm.json`：输入来源、尺寸、坐标和部件参数记录。

源模型目录：

`data/01_mesh/candidates/action4_structured_reference/`

---

## 6. 怎样转换成 HCCEPose/BOP 可用模型

转换脚本：

`scripts/01_mesh_generation/prepare_bop_model.py`

处理内容：

1. 读取结构化源 Mesh；
2. 按外接框中心重新居中；
3. 保持 `X、Y、Z` 坐标方向不变；
4. 校准到 `70.5 × 32.8 × 44.2 mm`；
5. 检查并修复法线方向；
6. 输出 BOP 命名的 `models/obj_000001.ply`；
7. 计算模型直径和外接框；
8. 输出 `models_info.json`；
9. 按固定顺序输出八个三维角点 `bbox_corners_mm.json`；
10. 用 `README_preprocess.json` 记录来源和全部变换。

当前稳定入口：

`data/01_mesh/current/models/obj_000001.ply`

固定八角点是物体三维外接框的八个角。后续网络预测它们在图像中的二维位置，
再结合相机内参使用 PnP 求解物体位姿。

---

## 7. 模型怎样证明“可用”

### 7.1 自动几何检查

检查脚本：

`scripts/01_mesh_generation/audit_step1.py`

当前结果：

```text
图片数量             10
重复图片数量         0
顶点数               63,744
三角面数             127,484
连通部件数           1
封闭网格             是
法线绕序一致         是
X/Y/Z尺寸            70.5 / 32.8 / 44.2 mm
尺寸相对误差         0%
自动发现问题         0
严格几何门槛         通过
```

报告：

`data/01_mesh/current/audit.json`

### 7.2 坐标方向预览

使用 `render_mesh_preview.py` 从正面、背面、右侧和顶部检查模型：

`data/01_mesh/current/preview_axes.png`

这一步用于确认镜头朝向、顶部方向和外接框尺寸，不只是检查文件能否打开。

### 7.3 HCCEPose 实际渲染

模型已经被 HCCEPose/BlenderProc 实际加载，生成 8 帧测试数据：

`data/02_synthetic/pilot_structured_action4_v2/`

每帧包含：

- RGB 彩色图；
- 深度图；
- 完整物体掩码；
- 可见区域掩码；
- 相机内参；
- 物体旋转和平移真值；
- BOP 格式场景标注。

因此当前“可用”的含义是：

> 模型的格式、尺度、坐标、拓扑和渲染链均已打通，可以继续生成训练数据。

它不代表真实视频上的位姿网络已经达到最终精度。

---

## 8. 它与后续考核流程是什么关系

```text
十张参考图片 + 官方尺寸
          ↓
当前 Action 4 工程 Mesh
          ↓
HCCEPose / BlenderProc 随机摆放、相机和光照渲染
          ↓
RGB + Depth + Mask + 已知 R/t
          ↓
用 R/t 和相机内参投影三维外接框八角点
          ↓
生成八通道角点 Heatmap 训练标签
          ↓
训练 ResNet / ViT 角点检测网络
          ↓
从真实 RGB 图预测八个二维角点
          ↓
二维角点 + 固定三维角点 + 相机内参
          ↓
PnP 求解 Action 4 的六自由度位姿
```

Mesh 决定了：

- 合成图中物体的轮廓和外观；
- 真实物理尺度；
- 三维坐标原点与三个轴的方向；
- 三维包围盒八角点的位置；
- Blender 渲染时物体与相机之间的真实位姿关系。

如果 Mesh 的长宽高、正反方向或镜头位置错误，后续即使网络损失下降，
预测出来的位姿也可能与真实 Action 4 不一致。

---

## 9. 当前模型的适用范围和限制

### 9.1 当前适合做的事情

- 验证 HCCEPose 合成数据流程；
- 生成 RGB、深度、掩码和位姿标注；
- 开发三维八角点到二维热力图的数据转换；
- 验证裁剪内参和 PnP 几何链路；
- 开始训练网络并发现后续系统问题；
- 作为更高质量模型到来前的稳定工程基线。

### 9.2 目前不能宣称的事情

- 不能宣称它是十张图片经 TripoSR 自动融合的结果；
- 不能宣称它是摄影测量重建真值；
- 不能宣称它达到厂家 CAD 精度；
- 不能宣称它已经恢复真实纹理和所有孔位；
- 不能仅凭 Mesh 通过渲染就宣称真实视频位姿效果已经合格。

### 9.3 可能影响真实测试的误差

- 镜头内部、文字、Logo和微小按键是近似的；
- 表面颜色不是照片级纹理；
- 屏幕反射和玻璃材质尚未真实建模；
- 部件位置主要依据目视参考而不是标定测量；
- 合成图与测试视频仍可能存在外观域差异。

如果真实视频效果不足，优先改进：

1. 使用同一台实物拍摄高重叠、无遮挡、曝光稳定的多圈照片；
2. 使用 COLMAP、Meshroom 等摄影测量方法恢复相机位姿和稠密几何；
3. 或使用真正支持多视图一致性的生成模型；
4. 在 Blender 中补充真实材质、屏幕反射和镜头玻璃；
5. 扩大背景、光照、模糊、遮挡和相机参数随机化；
6. 用少量真实标注图进行验证或微调。

---

## 10. 可以在汇报或答辩中怎样表述

推荐表述：

> 我首先复现了 TripoSR 单图三维生成流程，并把结果接入 HCCEPose 做实际
> 渲染检查。虽然单图结果在文件格式上可用，但出现了楔形、折叠和背面结构
> 错误，没有通过几何质量检查。为了避免错误 Mesh 污染后续训练数据，我参考
> 十张多视角 Action 4 图片和官方物理尺寸，程序化构造了机身、镜头、前后
> 屏幕、顶部按钮和侧面结构，再通过 0.45 毫米体素并集和 Marching Cubes
> 得到单连通封闭 Mesh。之后统一毫米尺度和 XYZ 坐标，导出 BOP 模型信息及
> 固定三维八角点。最终模型通过封闭性、法线、尺寸检查，并完成 HCCEPose
> 小规模渲染，因此可以作为当前位姿估计流程的工程模型。

如果老师追问“最终模型是不是 TripoSR 输出”，应直接回答：

> 不是。TripoSR 是已经复现和比较过的生成基线，但本次单图输出质量不合格；
> 当前模型是参考多视角图片和真实尺寸程序化生成的工程代理模型。

这样表述既能说明做过三维生成模型复现，也不会把最终模型来源说错。

---

## 11. 复现命令

在项目根目录执行：

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate triposr

# 1. 重新生成结构化源 Mesh
python scripts/01_mesh_generation/build_action4_structured_reference.py --force

# 2. 转换为统一毫米坐标和 BOP 模型
python scripts/01_mesh_generation/prepare_bop_model.py \
  data/01_mesh/candidates/action4_structured_reference/action4_structured_reference_mm.ply \
  data/01_mesh/current \
  --alignment axis-map \
  --axis-map x,y,z \
  --force

# 3. 严格检查
python scripts/01_mesh_generation/audit_step1.py \
  --product-photos data/00_raw/photos_reconstruction/DJI_Action_4_real \
  --mesh data/01_mesh/current/models/obj_000001.ply \
  --output-json data/01_mesh/current/audit.json \
  --strict

# 4. 生成四视角预览
python scripts/01_mesh_generation/render_mesh_preview.py \
  data/01_mesh/current/models/obj_000001.ply \
  data/01_mesh/current/preview_axes.png
```

执行第二步时会覆盖 `current` 中的模型元数据，但不会删除原始图片。

---

## 12. 关键文件索引

| 内容 | 路径 |
|------|------|
| 十张参考图片 | `data/00_raw/photos_reconstruction/DJI_Action_4_real/` |
| 结构化生成脚本 | `scripts/01_mesh_generation/build_action4_structured_reference.py` |
| BOP转换脚本 | `scripts/01_mesh_generation/prepare_bop_model.py` |
| 几何检查脚本 | `scripts/01_mesh_generation/audit_step1.py` |
| 结构化源模型 | `data/01_mesh/candidates/action4_structured_reference/action4_structured_reference_mm.ply` |
| 当前稳定模型 | `data/01_mesh/current/models/obj_000001.ply` |
| 模型尺寸信息 | `data/01_mesh/current/models/models_info.json` |
| 三维八角点 | `data/01_mesh/current/models/bbox_corners_mm.json` |
| 预处理来源记录 | `data/01_mesh/current/README_preprocess.json` |
| 自动验收报告 | `data/01_mesh/current/audit.json` |
| 坐标预览 | `data/01_mesh/current/preview_axes.png` |
| HCCEPose渲染测试 | `data/02_synthetic/pilot_structured_action4_v2/` |

