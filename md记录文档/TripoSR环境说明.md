# 第一步环境：TripoSR（图像 → 三维模型）

面向：浙大软院动手考核 · Step 1  
机器：本机 RTX 4060 Laptop 8GB

## 已就绪内容

| 项 | 状态 |
|----|------|
| NVIDIA 驱动 | `nvidia-smi` 可用（Driver 595.x） |
| Conda 环境 | `triposr`（Python 3.10） |
| PyTorch | `2.6.0+cu124`，`torch.cuda.is_available() == True` |
| TripoSR 代码 | `开源代码/TripoSR/` |
| 依赖 | omegaconf / transformers / rembg / trimesh / skimage 等 |
| marching cubes | **skimage 后备**（本机无完整 CUDA Toolkit 时 `torchmcubes` 编译失败，已打补丁） |
| 权重 | `开源代码/TripoSR/pretrained/model.ckpt`（约 1.6GB，需下完） |

## 每天上手

```bash
# 激活环境
source ~/miniconda3/etc/profile.d/conda.sh
conda activate triposr

# 验证 GPU
python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0))"

# 跑示例图
bash scripts/01_mesh_generation/run_triposr.sh 开源代码/TripoSR/examples/chair.png

# 跑你的 Action 4 图片
bash scripts/01_mesh_generation/run_triposr.sh /path/to/action4.png Mycode/action4_mesh
```

输出一般在对应目录的 `0/mesh.obj`。

冒烟测试已通过：`Mycode/step1_triposr_output/0/mesh.obj`（约 1MB）。

默认脚本**不开** `--bake-texture`（贴图烘焙在当前环境有 cuda/cpu 设备冲突）；Step 2 渲染用几何 mesh 即可，有需要再单独开贴图。

## 权重未下完时

```bash
bash scripts/01_mesh_generation/download_triposr_weights.sh
# 中断可重复执行，wget -c 会续传
```

## 8GB 显存注意

- 默认 `--mc-resolution 128`（脚本已设）
- 显存仍紧张可再降分辨率，或关掉 `--bake-texture`
- 桌面占用 GPU 时先关掉多余占用显存的程序

## 下一步（考核流程）

1. 得到 Action 4 的 mesh（obj/ply）
2. 转成 HCCEPose / BOP 需要的 `obj_000001.ply`，中心化 + 尺度（毫米）
3. 用 HCCEPose `s1_*` / `s2_*` 渲染训练数据

## 备注

- 修改过：`开源代码/TripoSR/tsr/models/isosurface.py`（torchmcubes → skimage fallback）
- 国内建议保持：`export HF_ENDPOINT=https://hf-mirror.com`
- 本机未装 `git`；若需要可：`sudo apt install git`
