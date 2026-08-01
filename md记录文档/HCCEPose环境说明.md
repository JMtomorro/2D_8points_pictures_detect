# HCCEPose 渲染环境说明

> 日期：2026-07-28  
> 用途：Step 2 BlenderProc / `bpy` 合成数据渲染

---

## 环境名

`hccepose`（与 Step 1 的 `triposr` 分离）

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate hccepose
```

## 关键版本（已验证）

| 组件 | 版本 |
|------|------|
| Python | 3.10.20（CPython，勿装 GraalPy） |
| PyTorch | 2.6.0+cu124 |
| CUDA | 可用（RTX 4060 Laptop） |
| numpy | 1.26.4 |
| bpy | 3.6.0 |
| blenderproc | 本地 `开源代码/HCCEPose`（经 `.pth` 注入） |
| kasal-6d / trimesh / opencv / pymeshlab / imageio | 已装 |

**未装**：`glumpy`、`mathutils`（编译依赖 Eigen；`bpy` 自带 mathutils，s2 不强制 glumpy）。

## 一键安装脚本

```bash
bash /home/shennanfeng/Desktop/3D-vision_project/scripts/02_synthetic_data/setup_hccepose_env.sh
```

注意：**不要** `conda install eigen` 等会把解释器换成 GraalPy 的包。

## 材质与数据

- CC0Textures：`data/02_synthetic/assets/cc0textures-512/`（约 4962 个文件）
- BOP 模型：`data/02_synthetic/bop_action4/models/obj_000001.ply`

## 冒烟渲染示例

```bash
conda activate hccepose
cd /home/shennanfeng/Desktop/3D-vision_project/开源代码/HCCEPose
./s2_p1_gen_pbr_data.sh \
  0 \
  1 \
  /home/shennanfeng/Desktop/3D-vision_project/data/02_synthetic/assets/cc0textures-512 \
  /home/shennanfeng/Desktop/3D-vision_project/data/02_synthetic/bop_action4 \
  /home/shennanfeng/Desktop/3D-vision_project/开源代码/HCCEPose/s2_p1_gen_pbr_data.py
```
